"""Parcours des pages avec l'outil de test de Streamlit."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

RACINE = Path(__file__).resolve().parent.parent
METHODES = ["César", "Affine", "Vigenère", "Hill", "Feistel", "DES", "3DES", "AES", "RSA"]


def bouton(app, nom):
    return next(b for b in app.button if b.label == nom)


class Pages(unittest.TestCase):
    def ouvrir(self, page=None):
        app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
        if page:
            app.switch_page(page).run()
        self.assertFalse(app.exception)
        return app

    def test_accueil(self):
        app = self.ouvrir()
        self.assertEqual([b.label for b in app.button], ["Chiffrer une image", "Chiffrer un texte"])

    def test_espace_image(self):
        self.assertIn("Dimensions", [m.label for m in self.ouvrir("vues/image.py").metric])

    def test_aller_retour_de_chaque_methode(self):
        for methode in METHODES:
            with self.subTest(methode):
                app = self.ouvrir("vues/texte.py")
                app.selectbox[0].select(methode).run()
                app.text_area(key="texte_saisi").input("Bonjour").run()
                bouton(app, "Chiffrer").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(app.success, [e.value for e in app.error])
                bouton(app, "Déchiffrer ce résultat").click().run()
                bouton(app, "Déchiffrer").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(app.code[0].value.upper().startswith("BONJOUR"))

    def test_rsa_oaep_garde_les_cles(self):
        app = self.ouvrir("vues/texte.py")
        app.selectbox[0].select("RSA").run()
        version = next(r for r in app.radio if r.label == "Version")
        version.set_value("RSA-OAEP").run()
        self.assertTrue(app.error)  # aucune clé pour l'instant
        bouton(app, "Générer une paire de clés (2048 bits)").click().run()
        privee = app.text_area(key="pem_privee").value
        self.assertIn("PRIVATE KEY", privee)
        app.text_area(key="texte_saisi").input("Été 🔐").run()
        bouton(app, "Chiffrer").click().run()
        self.assertTrue(app.success)
        chiffre = app.code[0].value
        app.selectbox[0].select("César").run()
        app.selectbox[0].select("RSA").run()
        next(r for r in app.radio if r.label == "Version").set_value("RSA-OAEP").run()
        self.assertEqual(app.text_area(key="pem_privee").value, privee)
        app.segmented_control(key="sens").set_value("Déchiffrer").run()
        app.text_area(key="texte_saisi").input(chiffre).run()
        bouton(app, "Déchiffrer").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.code[0].value, "Été 🔐")

    def test_cle_invalide_affiche_une_erreur(self):
        app = self.ouvrir("vues/texte.py")
        app.selectbox[0].select("AES").run()
        app.text_input(key="cle_AES").input("court").run()
        self.assertFalse(app.exception)
        self.assertIn("il en faut 16", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
