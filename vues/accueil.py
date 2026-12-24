"""Page d'accueil : choix entre le chiffrement d'image et le chiffrement de texte."""

import streamlit as st

from src import interface as ui


def carte(titre: str, description: str, detail: str, bouton: str, page: str) -> None:
    with st.container(border=True):
        st.html(f'<div class="choix8"><b>{titre}</b><p>{description}</p><small>{detail}</small></div>')
        if st.button(bouton, type="primary", width="stretch"):
            st.switch_page(page)


# L'image et son résultat occupent plusieurs centaines de Mo : on les libère en quittant l'espace Image.
for cle in ("pipeline", "image_importee"):
    st.session_state.pop(cle, None)

ui.header("Que voulez-vous chiffrer ?", "Choisissez un espace. Vous pourrez en changer à tout moment.")
gauche, droite = st.columns(2)
with gauche:
    carte(
        "Une image",
        "Importez une photo, obtenez un PNG chiffré, puis retrouvez l’image exacte avec la même clé.",
        "Cartes chaotiques · S-Box · Analyses statistiques",
        "Chiffrer une image",
        "vues/image.py",
    )
with droite:
    carte(
        "Un texte",
        "Chiffrez et déchiffrez un message avec les méthodes du cours, de César à RSA, en suivant les calculs.",
        "César · Affine · Vigenère · Hill · Feistel · DES · 3DES · AES · RSA",
        "Chiffrer un texte",
        "vues/texte.py",
    )
