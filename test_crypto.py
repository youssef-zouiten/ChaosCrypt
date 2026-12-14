"""Tests unitaires pour le moteur cryptographique et statistique du Projet 8."""

from __future__ import annotations

import unittest

import numpy as np

from src.chaos import ChaosKey, generer_elements, logistic_map, pwlcm, tent_map, validate_key
from src.cipher import calculer_iv, chiffrer_image, dechiffrer_image
from src.metrics import (
    analyser_correlations,
    analyser_entropie_rgb,
    analyser_espace_cles,
    calcul_entropie,
    calcul_npcr_uaci,
    evaluer_reconstruction,
)
from src.samples import generate_sample_image, image_to_png_bytes, load_image_rgb


class TestProjet8Crypto(unittest.TestCase):
    """Vérifie la conformité mathématique avec le notebook Projet8."""

    def test_chaotic_maps_bounds(self) -> None:
        size = 1000
        u = logistic_map(0.2, 4.0, size)
        v = tent_map(0.3141592653589793, size, q=0.49)
        w = pwlcm(0.35, 0.4, size)

        for seq in (u, v, w):
            self.assertEqual(len(seq), size)
            self.assertTrue(np.all(np.isfinite(seq)))
            self.assertTrue(np.all((seq >= 0.0) & (seq <= 1.0)))

    def test_key_validation(self) -> None:
        validate_key(ChaosKey())
        with self.assertRaises(ValueError):
            validate_key(ChaosKey(x0=0.0))
        with self.assertRaises(ValueError):
            validate_key(ChaosKey(p=0.5))
        with self.assertRaises(ValueError):
            validate_key(ChaosKey(r=4.1))

    def test_sbox_bijectivity(self) -> None:
        elems = generer_elements(32, 32, ChaosKey())
        expected = np.arange(256, dtype=np.uint8)
        self.assertTrue(np.array_equal(np.sort(elems.P1), expected))
        self.assertTrue(np.array_equal(np.sort(elems.P2), expected))

        for row in range(256):
            self.assertTrue(np.array_equal(np.sort(elems.SB1[row]), expected))
            self.assertTrue(np.array_equal(np.sort(elems.SB2[row]), expected))
            self.assertTrue(np.array_equal(elems.SB1_inv[row, elems.SB1[row]], expected))
            self.assertTrue(np.array_equal(elems.SB2_inv[row, elems.SB2[row]], expected))

    def test_encrypt_decrypt_exact_roundtrip(self) -> None:
        img = generate_sample_image("Damier RGB (128x128)")
        key = ChaosKey()
        enc, elems = chiffrer_image(img, key=key)
        dec, _ = dechiffrer_image(enc.encrypted_image, key=key, elements=elems)

        self.assertEqual(enc.encrypted_image.shape, img.shape)
        self.assertEqual(enc.iv, dec.iv_recomputed)
        self.assertTrue(np.array_equal(img, dec.decrypted_image))

        metrics = evaluer_reconstruction(img, dec.decrypted_image)
        self.assertEqual(metrics["MSE"], 0.0)
        self.assertEqual(metrics["Reconstruction (%)"], 100.0)

    def test_png_lossless_roundtrip(self) -> None:
        img = generate_sample_image("Damier RGB (128x128)")
        key = ChaosKey()
        enc, _ = chiffrer_image(img, key=key)
        png_bytes = image_to_png_bytes(enc.encrypted_image)
        reloaded_enc = load_image_rgb(png_bytes)
        dec, _ = dechiffrer_image(reloaded_enc, key=key)
        self.assertTrue(np.array_equal(img, dec.decrypted_image))

    def test_wrong_key_fails_decryption(self) -> None:
        img = generate_sample_image("Damier RGB (128x128)")
        enc, _ = chiffrer_image(img, key=ChaosKey())
        wrong_key = ChaosKey(x0=0.2 + 1e-14)
        dec_wrong, _ = dechiffrer_image(enc.encrypted_image, key=wrong_key)
        self.assertFalse(np.array_equal(img, dec_wrong.decrypted_image))

    def test_iv_ignores_first_pixel(self) -> None:
        v1 = np.array([10, 20, 30, 1, 2, 3, 4, 5, 6], dtype=np.uint8)
        v2 = np.array([99, 20, 30, 1, 2, 3, 4, 5, 6], dtype=np.uint8)
        self.assertEqual(calculer_iv(v1), calculer_iv(v2))

    def test_statistical_metrics(self) -> None:
        img = generate_sample_image("Damier RGB (128x128)")
        enc, elems = chiffrer_image(img, key=ChaosKey())
        df_ent = analyser_entropie_rgb(img, enc.encrypted_image)
        self.assertTrue((df_ent["Entropie chiffrée (bits)"] > 7.9).all())

        df_corr, _ = analyser_correlations(img, enc.encrypted_image, n_pairs=1000)
        self.assertTrue((df_corr["Corrélation chiffrée"].abs() < 0.1).all())

        x_mod = img.reshape(-1).copy()
        x_mod[-1] ^= np.uint8(1)
        enc_mod, _ = chiffrer_image(x_mod.reshape(img.shape), elements=elems)
        npcr, uaci = calcul_npcr_uaci(enc.encrypted_image, enc_mod.encrypted_image)
        self.assertGreater(npcr, 95.0)
        self.assertGreater(uaci, 25.0)

        df_ks = analyser_espace_cles()
        self.assertTrue(df_ks["Supérieur à 2^100"].all())
        self.assertLessEqual(calcul_entropie(enc.encrypted_image[:, :, 0]), 8.0)


if __name__ == "__main__":
    unittest.main()
