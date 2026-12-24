"""Méthodes de texte : exemples du cours, vecteurs de référence, réversibilité et clés refusées."""

import unittest

from Crypto.Cipher import AES, DES

from src import texte as t

PHRASE = "L'élève à 8 h 30 : « cryptographie », cœur & sécurité ! " * 20
CLE_3DES = b"0123456789abcdefFEDCBA98"


class ExemplesDuCours(unittest.TestCase):
    def test_arithmetique(self):
        self.assertEqual(t.pgcd(252, 198), 18)
        self.assertEqual(t.inverse_modulaire(17, 43), 38)
        self.assertEqual(t.inverse_matrice_modulaire([[3, 3], [2, 5]], 26), [[15, 17], [20, 9]])

    def test_cesar(self):
        clair = "RENDEZ VOUS DEMAIN MIDI"
        self.assertEqual(t.chiffrer_cesar(clair, 3), "UHQGHC YRXV GHPDLQ PLGL")
        self.assertEqual(t.chiffrer_cesar(clair, 7), "YLUKLG CVBZ KLTHPU TPKP")
        secret = "SEGELAZEW AOP QJ LNKFAP Z AJYUYHKLAZEA CNWPQEPA AYNEPA YKKLANWPERAIAJP"
        self.assertEqual(t.frequences(secret)[0][0], "A")
        self.assertTrue(t.dechiffrer_cesar(secret, 22).startswith("WIKIPEDIA EST UN PROJET"))

    def test_affine(self):
        self.assertEqual(t.chiffrer_affine("HELLO", 5, 8), "RCLLA")
        self.assertEqual(t.dechiffrer_affine("VLNQXKNJX", 3, 11), "MASTERSIE")

    def test_vigenere(self):
        self.assertEqual(t.chiffrer_vigenere("SALUT", "CLEF"), "ULPZV")  # le cours imprime ULPAV
        self.assertEqual(t.dechiffrer_vigenere("QNKXRJWLKXREMALIYAKRFX", "ENS"), "MASTERSYSTEMINTELIGENT")

    def test_hill(self):
        self.assertEqual(t.chiffrer_hill("HI", [[3, 3], [2, 5]]), "TC")
        self.assertEqual(t.dechiffrer_hill("KYABCPIYAT", [[3, 4], [2, 5]]), "MASTERSIEX")

    def test_feistel_identique_au_notebook(self):
        self.assertEqual(t.chiffrer_feistel("Master SIE à Meknès", "msie").hex(),
                         "4d42d63f49f41f0500253eb8599c4507fc32f3783c40")
        self.assertEqual(t.chiffrer_feistel("HI", "ab").hex(), "25f86b41")

    def test_rsa(self):
        cles = t.generer_cles_rsa(3, 11)
        self.assertEqual(cles, {"n": 33, "phi": 20, "e": 3, "d": 7})
        self.assertEqual(t.chiffrer_rsa("CALCUL", (3, 33)), "27 01 12 27 21 12")
        self.assertEqual(t.dechiffrer_rsa("27 01 12 27 21 12", (7, 33)), "CALCUL")


class VecteursDeReference(unittest.TestCase):
    """PyCryptodome et l'enchaînement ECB/CBC, face à des valeurs publiées."""

    def test_aes_exercice_page_99(self):
        cle = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
        clair = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
        self.assertEqual(AES.new(cle, AES.MODE_ECB).encrypt(clair).hex(), "3925841d02dc09fbdc118597196a0b32")

    def test_des(self):
        cle, clair = bytes.fromhex("133457799bbcdff1"), bytes.fromhex("0123456789abcdef")
        self.assertEqual(DES.new(cle, DES.MODE_ECB).encrypt(clair).hex(), "85e813540f0ab405")

    def test_cbc_commence_par_iv(self):
        cle = b"0123456789abcdef"
        c = t.chiffrer_aes("bonjour", cle, "CBC")
        self.assertEqual(len(c), 32)
        self.assertEqual(AES.new(cle, AES.MODE_CBC, iv=c[:16]).decrypt(c[16:]), b"bonjour" + bytes([9]) * 9)
        self.assertNotEqual(c, t.chiffrer_aes("bonjour", cle, "CBC"))


class Reversibilite(unittest.TestCase):
    textes = ["", "a", "Bonjour", "deux mots", PHRASE]

    def test_classiques(self):
        k3 = [[6, 24, 1], [13, 16, 10], [20, 17, 15]]
        for x in self.textes:
            n, l = t.normaliser(x), t.lettres_seules(x)
            self.assertEqual(t.dechiffrer_cesar(t.chiffrer_cesar(x, 25), 25), n)
            self.assertEqual(t.dechiffrer_affine(t.chiffrer_affine(x, 17, 3), 17, 3), n)
            self.assertEqual(t.dechiffrer_vigenere(t.chiffrer_vigenere(x, "Clé"), "Clé"), n)
            clair = t.dechiffrer_hill(t.chiffrer_hill(x, k3), k3)
            self.assertTrue(clair.startswith(l))
            self.assertEqual(clair[len(l):].strip("X"), "")
            self.assertEqual(t.dechiffrer_rsa(t.chiffrer_rsa(x, (17, 3233)), (2753, 3233)), l)

    def test_modernes(self):
        publique, privee = t.generer_cles_rsa_oaep(1024)
        for x in self.textes + ["日本 🔐"]:
            self.assertEqual(t.dechiffrer_feistel(t.chiffrer_feistel(x, "clé"), "clé"), x)
            self.assertEqual(t.dechiffrer_rsa_oaep(t.chiffrer_rsa_oaep(x, publique), privee), x)
            for mode in ("ECB", "CBC"):
                self.assertEqual(t.dechiffrer_des(t.chiffrer_des(x, b"8 octets", mode), b"8 octets", mode), x)
                self.assertEqual(t.dechiffrer_3des(t.chiffrer_3des(x, CLE_3DES, mode), CLE_3DES, mode), x)
                for taille in (16, 24, 32):
                    self.assertEqual(t.dechiffrer_aes(t.chiffrer_aes(x, b"k" * taille, mode), b"k" * taille, mode), x)


class Refus(unittest.TestCase):
    def test_cles_et_textes_invalides(self):
        publique, _ = t.generer_cles_rsa_oaep(1024)
        appels = [
            lambda: t.chiffrer_affine("a", 13, 1),
            lambda: t.chiffrer_vigenere("a", "123"),
            lambda: t.chiffrer_hill("a", [[2, 4], [2, 4]]),
            lambda: t.dechiffrer_hill("ABC", [[3, 3], [2, 5]]),
            lambda: t.chiffrer_feistel("a", ""),
            lambda: t.dechiffrer_feistel(b"123", "k"),
            lambda: t.chiffrer_des("a", b"court"),
            lambda: t.chiffrer_3des("a", b"12345678" * 3),
            lambda: t.chiffrer_aes("a", b"court"),
            lambda: t.dechiffrer_aes(b"\0" * 16, b"k" * 16, "CBC"),
            lambda: t.generer_cles_rsa(4, 11),
            lambda: t.generer_cles_rsa(11, 11),
            lambda: t.generer_cles_rsa(3, 5),
            lambda: t.generer_cles_rsa(3, 11, 4),
            lambda: t.dechiffrer_rsa("99", (7, 33)),
            lambda: t.dechiffrer_rsa("abc", (7, 33)),
            lambda: t.chiffrer_rsa_oaep("a", "pas une clé"),
            lambda: t.dechiffrer_rsa_oaep(b"\0" * 128, publique),
        ]
        for i, appel in enumerate(appels):
            with self.subTest(i), self.assertRaises(ValueError):
                appel()

    def test_mauvaise_cle_aes(self):
        chiffre = t.chiffrer_aes(PHRASE, b"a" * 16)
        with self.assertRaises(ValueError):
            t.dechiffrer_aes(chiffre, b"b" * 16)


if __name__ == "__main__":
    unittest.main()
