"""Toute image doit pouvoir être chiffrée, avec le même résultat que le notebook."""
import io
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from src import chaos, samples
from src.chaos import ChaosKey, generer_elements
from src.cipher import chiffrer_image, dechiffrer_image
from src.samples import image_to_png_bytes, load_image_rgb


def reference_notebook(image, k):
    """Transcription directe des boucles Python du notebook."""
    n, m, _ = image.shape
    taille = 3 * n * m
    u, v, w = [k.x0], [k.v0], [k.w0]
    p, q = k.p, k.q_tent
    for _ in range(taille - 1):
        u.append(k.r * u[-1] * (1 - u[-1]))
        x = v[-1]
        v.append(x / q if x < q else (1 - x) / (1 - q))
        x = w[-1]
        if 0 <= x < p:
            w.append(x / p)
        elif p <= x < 0.5:
            w.append((x - p) / (0.5 - p))
        elif 0.5 <= x < 1 - p:
            w.append((1 - p - x) / (0.5 - p))
        else:
            w.append((1 - x) / p)
    u, v, w = map(np.array, (u, v, w))
    al, bl, cl = ((np.floor(s * 10**14) % 256).astype(np.uint8) for s in (u, v, w))
    c = u[: n * m] >= w[: n * m]
    sb1 = [np.argsort(al[:256], kind="stable")]
    sb2 = [np.argsort(bl[:256], kind="stable")]
    for i in range(1, 256):
        sb1.append(np.roll(sb1[-1], -int(al[i])))
        sb2.append(np.roll(sb2[-1], -int(bl[i])))
    x = image.reshape(-1) ^ al
    pix = x.reshape(-1, 3)
    x[0] ^= np.uint8(int((pix[1:, 0] ^ pix[1:, 1] ^ pix[1:, 2]).astype(np.uint64).sum()) % 256)
    y = np.zeros(taille, np.uint8)
    y[0] = x[0]
    for i in range(1, taille):
        y[i] = (sb2 if c[i // 3] else sb1)[cl[i]][x[i] ^ y[i - 1]]
    return y.reshape(image.shape)


def photo(largeur, hauteur):
    y, x = np.mgrid[0:hauteur, 0:largeur]
    return Image.fromarray(np.stack([x * 255 // largeur, y * 255 // hauteur, (x + y) % 256], -1).astype(np.uint8))


def fichier(img, fmt, **options):
    buf = io.BytesIO()
    img.save(buf, fmt, **options)
    return buf.getvalue()


class TouteImage(unittest.TestCase):
    def aller_retour(self, image, key=ChaosKey()):
        enc, _ = chiffrer_image(image, key=key)
        relu = load_image_rgb(image_to_png_bytes(enc.encrypted_image), cipher=True)
        dec, _ = dechiffrer_image(relu, key=key)
        np.testing.assert_array_equal(dec.decrypted_image, image)

    def test_identique_au_notebook(self):
        image = np.asarray(photo(97, 61)).copy()
        for key in (ChaosKey(), ChaosKey(x0=0.61, r=3.91, v0=0.27, q_tent=0.33, w0=0.72, p=0.18)):
            for bloc in (chaos.TAILLE_BLOC, 999):  # une passe, puis plusieurs blocs
                with mock.patch.object(chaos, "TAILLE_BLOC", bloc):
                    enc, _ = chiffrer_image(image, key=key)
                np.testing.assert_array_equal(enc.encrypted_image, reference_notebook(image, key))

    @mock.patch.object(samples, "MAX_PIXELS", 12_500_000)
    def test_tailles(self):
        for taille in [(1920, 1080), (3840, 2160), (4032, 3024), (86, 1), (1, 86), (333, 77)]:
            with self.subTest(taille=taille):
                image = load_image_rgb(fichier(photo(*taille), "PNG"))
                self.assertEqual(image.shape, (taille[1], taille[0], 3))
                self.aller_retour(image)

    def test_formats(self):
        base = photo(320, 200)
        cas = {fmt: fichier(base, fmt) for fmt in ("PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF", "AVIF", "HEIF")}
        cas["MPO"] = fichier(base, "MPO", save_all=True, append_images=[photo(80, 50)])
        cas["GIF animé"] = fichier(base, "GIF", save_all=True, append_images=[photo(320, 200).rotate(90)])
        for mode in ("L", "P", "RGBA", "LA", "1"):
            cas[mode] = fichier(base.convert(mode), "PNG")
        cas["CMYK"] = fichier(base.convert("CMYK"), "JPEG")
        for nom, data in cas.items():
            with self.subTest(nom=nom):
                image = load_image_rgb(data)
                self.assertEqual(image.shape, (200, 320, 3))
                self.aller_retour(image)

    def test_gris_16_bits(self):
        gris = np.linspace(0, 65535, 6400).astype(np.uint16).reshape(80, 80)
        image = load_image_rgb(fichier(Image.fromarray(gris), "PNG"))
        np.testing.assert_array_equal(image[:, :, 0], gris >> 8)

    def test_rotation_telephone(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        self.assertEqual(load_image_rgb(fichier(photo(320, 200), "JPEG", exif=exif)).shape, (320, 200, 3))

    def test_image_trop_grande_reduite(self):
        with mock.patch.object(samples, "MAX_PIXELS", 10_000):
            for fmt in ("PNG", "JPEG"):
                infos = {}
                image = load_image_rgb(fichier(photo(400, 300), fmt), infos=infos)
                self.assertEqual(infos["taille_origine"], (400, 300))
                self.assertEqual(image.shape, (86, 115, 3))
                self.aller_retour(image)
            with self.assertRaises(ValueError):  # un chiffré réduit serait indéchiffrable
                load_image_rgb(fichier(photo(400, 300), "PNG"), cipher=True)


if __name__ == "__main__":
    unittest.main()
