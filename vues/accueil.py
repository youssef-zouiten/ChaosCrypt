"""Page d'accueil : choix entre le chiffrement d'image et le chiffrement de texte."""

import streamlit as st

from src import interface as ui


def carte(titre: str, description: str, detail: str, bouton: str, page: str) -> None:
    with st.container(border=True):
        st.html(f'<div class="choix8"><b>{titre}</b><p>{description}</p><small>{detail}</small></div>')
        if st.button(bouton, type="primary", width="stretch"):
            st.switch_page(page)


# L'image importée peut occuper 25 Mo : on la libère en quittant l'espace Image.
st.session_state.pop("image_importee", None)

ui.header("ChaosCrypt", "Plateforme interactive de chiffrement d’images et de textes")
st.subheader("Que voulez-vous chiffrer ?")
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
        "Chiffrez et déchiffrez un message avec neuf méthodes, de César à RSA, en suivant les calculs.",
        "César · Affine · Vigenère · Hill · Feistel · DES · 3DES · AES · RSA",
        "Chiffrer un texte",
        "vues/texte.py",
    )
