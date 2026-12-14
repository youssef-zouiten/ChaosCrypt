"""Utilitaires de chargement, conversion et génération d'images de test."""

from __future__ import annotations

import io
from typing import BinaryIO

import numpy as np
from PIL import Image


def load_image_rgb(source: BinaryIO | bytes) -> np.ndarray:
    """Charge une image depuis un flux binaire et la convertit en tableau RGB uint8."""
    if isinstance(source, bytes):
        stream = io.BytesIO(source)
    else:
        stream = source
    img = Image.open(stream).convert("RGB")
    return np.array(img, dtype=np.uint8)


def image_to_png_bytes(image_rgb: np.ndarray) -> bytes:
    """Encode une image RGB uint8 en PNG sans perte (indispensable pour les images chiffrées)."""
    img = Image.fromarray(image_rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_sample_image(kind: str = "Mire Chromatique (256x256)") -> np.ndarray:
    """Génère une image de démonstration synthétique RGB sans dépendance externe."""
    if kind == "Damier RGB (128x128)":
        n, m = 128, 128
        yy, xx = np.mgrid[0:n, 0:m]
        block = ((yy // 16) + (xx // 16)) % 2
        img = np.zeros((n, m, 3), dtype=np.uint8)
        img[:, :, 0] = np.where(block == 0, 230, 35)
        img[:, :, 1] = ((xx * 2) % 256).astype(np.uint8)
        img[:, :, 2] = np.where(block == 1, 220, 45)
        return img

    if kind == "Ondes Sinusoïdales (256x256)":
        n, m = 256, 256
        yy, xx = np.mgrid[0:n, 0:m]
        r = (127.5 + 127.5 * np.sin(xx / 14.0) * np.cos(yy / 18.0)).astype(np.uint8)
        g = (127.5 + 127.5 * np.sin((xx + yy) / 20.0)).astype(np.uint8)
        b = (127.5 + 127.5 * np.cos((xx - yy) / 16.0)).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)

    # Par défaut : Mire Chromatique (256x256)
    n, m = 256, 256
    yy, xx = np.mgrid[0:n, 0:m]
    img = np.zeros((n, m, 3), dtype=np.uint8)
    img[:, :, 0] = xx.astype(np.uint8)
    img[:, :, 1] = yy.astype(np.uint8)
    img[:, :, 2] = ((255 - xx + yy) // 2).astype(np.uint8)

    # Ajout d'un cercle et d'un rectangle géométriques pour visualiser les contours
    cy, cx = n // 2, m // 2
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    mask_circle = dist2 <= 55**2
    img[mask_circle] = np.array([250, 220, 60], dtype=np.uint8)
    img[30:85, 30:85] = np.array([20, 40, 120], dtype=np.uint8)
    img[170:225, 170:225] = np.array([210, 50, 90], dtype=np.uint8)
    return img


SAMPLE_NAMES = [
    "Mire Chromatique (256x256)",
    "Ondes Sinusoïdales (256x256)",
    "Damier RGB (128x128)",
]
