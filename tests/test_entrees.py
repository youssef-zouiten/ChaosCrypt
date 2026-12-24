import unittest
import json
import numpy as np
from src.imports import lire_cle, ChaosKey
from src.samples import load_image_rgb, image_to_png_bytes
from src.cipher import chiffrer_image, dechiffrer_image


class Entrees(unittest.TestCase):
    def test_json(self):
        k = ChaosKey(q_tent=0.47)
        self.assertEqual(lire_cle(json.dumps(k.to_dict()).encode()), k)

    def test_rejet_json(self):
        for data in [b'{}', b'[]', b'!', b'a'*4097, json.dumps(dict(ChaosKey().to_dict(), p=False)).encode()]:
            with self.assertRaises(ValueError):
                lire_cle(data)

    def test_image_invalide(self):
        for data in [b'abc', image_to_png_bytes(np.zeros((8, 8, 3), np.uint8))]:
            with self.assertRaises(ValueError):
                load_image_rgb(data)

    def test_type(self):
        with self.assertRaises(ValueError):
            chiffrer_image(np.zeros((16, 16, 3)))

    def test_relecture(self):
        x = np.arange(258, dtype=np.uint8).reshape(2, 43, 3)
        y, _ = chiffrer_image(x)
        z = load_image_rgb(image_to_png_bytes(y.encrypted_image), cipher=True)
        result, _ = dechiffrer_image(z)
        np.testing.assert_array_equal(result.decrypted_image, x)
