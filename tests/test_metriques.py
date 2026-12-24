"""Les métriques calculées par histogramme doivent égaler les formules directes."""
import unittest

import numpy as np

from src.metrics import calcul_npcr_uaci, evaluer_reconstruction


class Metriques(unittest.TestCase):
    def test_formules_directes(self):
        rng = np.random.default_rng(1)
        a, b = rng.integers(0, 256, (2, 40, 50, 3), dtype=np.uint8)
        ecart = np.abs(a.astype(float) - b.astype(float))
        npcr, uaci = calcul_npcr_uaci(a, b)
        self.assertAlmostEqual(npcr, np.mean(ecart > 0) * 100)
        self.assertAlmostEqual(uaci, np.mean(ecart / 255) * 100)
        rec = evaluer_reconstruction(a, b)
        self.assertAlmostEqual(rec["MSE"], np.mean(ecart**2))
        self.assertEqual(rec["Erreur maximale"], ecart.max())
        self.assertEqual(rec["Composantes différentes"], np.count_nonzero(ecart))
