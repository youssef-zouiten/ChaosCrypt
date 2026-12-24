"""Utilitaires de chargement, conversion et génération d'images de test."""

from __future__ import annotations

import io
import math
import os
from typing import BinaryIO

import numpy as np
from PIL import Image
from pillow_heif import register_heif_opener


register_heif_opener()

# Extensions proposées à l'import, et formats Pillow correspondants.
EXTENSIONS = ["png", "jpg", "jpeg", "jfif", "webp", "bmp", "gif", "tif", "tiff", "avif", "heic", "heif"]
FORMATS = ["PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF", "AVIF", "HEIF"]

MIN_PIXELS = 86  # 3 × N × M ≥ 256 pour construire P1 et P2
# Au-delà, l'image est réduite avant chiffrement pour tenir dans la mémoire du serveur (~1 Go).
# PIXELLAB_MAX_PIXELS est l'ancien nom de ce réglage, toujours accepté.
MAX_PIXELS = int(os.environ.get("CHAOSCRYPT_MAX_PIXELS") or os.environ.get("PIXELLAB_MAX_PIXELS") or 8_300_000)
# Au-delà, le fichier n'est pas décodé.
MAX_DECODE = 120_000_000
COTE_APERCU = 1200


def load_image_rgb(source: BinaryIO | bytes, *, cipher=False, infos: dict | None = None) -> np.ndarray:
    """Charge une image et la convertit en tableau RGB uint8.

    Si l'image dépasse MAX_PIXELS elle est réduite, et `infos["taille_origine"]` reçoit
    sa taille (largeur, hauteur) d'origine. Une image chiffrée n'est jamais réduite.
    """
    stream = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        with Image.open(stream, formats=["PNG"] if cipher else FORMATS) as img:
            pixels = img.width * img.height
            if pixels < MIN_PIXELS:
                raise ValueError(f"L'image doit contenir au moins {MIN_PIXELS} pixels.")
            if cipher:
                if img.mode != "RGB":
                    raise ValueError("Utilisez le PNG RGB exporté par cette application.")
                if pixels > MAX_PIXELS:
                    raise ValueError(f"L'image chiffrée dépasse {MAX_PIXELS:,} pixels.".replace(",", " "))
                return np.array(img, dtype=np.uint8)

            if pixels > MAX_DECODE:
                raise ValueError(f"L'image dépasse {MAX_DECODE // 1_000_000} millions de pixels.")
            taille_origine = img.size
            cible = None
            if pixels > MAX_PIXELS:
                facteur = math.sqrt(MAX_PIXELS / pixels)
                cible = (max(1, int(img.width * facteur)), max(1, int(img.height * facteur)))
                img.draft("RGB", cible)  # décodage JPEG allégé, sans effet sur les autres formats

            # Une photo de téléphone est stockée couchée avec une consigne de rotation.
            rotation = img.getexif().get(ORIENTATION, 1)
            rgb = _en_rgb(img)
            if cible is not None:
                rgb = rgb.resize(cible, Image.Resampling.LANCZOS)
            if rotation in ROTATIONS:
                rgb = rgb.transpose(ROTATIONS[rotation])
                if rotation >= 5:
                    taille_origine = taille_origine[::-1]
            if cible is not None and infos is not None:
                infos["taille_origine"] = taille_origine
            return np.array(rgb, dtype=np.uint8)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Image illisible, endommagée ou dans un format non pris en charge.") from exc


ORIENTATION = 0x0112
ROTATIONS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _en_rgb(img: Image.Image) -> Image.Image:
    """Convertit en RGB 8 bits (première image seulement pour un GIF animé)."""
    if img.mode.startswith("I;16") or (img.mode == "I" and img.format == "PNG"):
        # Pillow écrêterait les gris 16 bits à 255 : on garde l'octet de poids fort.
        return Image.fromarray((np.asarray(img).astype(np.uint32) >> 8).astype(np.uint8)).convert("RGB")
    return img.convert("RGB")


def apercu(image_rgb: np.ndarray) -> np.ndarray:
    """Version allégée pour l'affichage. Les téléchargements gardent tous les pixels."""
    pas = math.ceil(max(image_rgb.shape[:2]) / COTE_APERCU)
    return image_rgb[::pas, ::pas].copy() if pas > 1 else image_rgb


def image_to_png_bytes(image_rgb: np.ndarray) -> bytes:
    """Encode une image RGB uint8 en PNG sans perte (indispensable pour les images chiffrées)."""
    buf = io.BytesIO()
    # Un chiffré ressemble à du bruit : compresser davantage ne réduit pas le fichier.
    Image.fromarray(image_rgb).save(buf, format="PNG", compress_level=1)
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
