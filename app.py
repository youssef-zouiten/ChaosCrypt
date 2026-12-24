"""PixelLab : point d'entrée Streamlit. L'accueil mène à l'espace Image ou à l'espace Texte."""

import streamlit as st

from src import interface as ui

st.set_page_config(
    page_title="PixelLab · Projet 8",
    page_icon=":material/layers:",
    layout="wide",
    initial_sidebar_state="expanded",
)

page = st.navigation(
    [
        st.Page("vues/accueil.py", title="PixelLab · Accueil", default=True),
        st.Page("vues/image.py", title="PixelLab · Image", url_path="image"),
        st.Page("vues/texte.py", title="PixelLab · Texte", url_path="texte"),
    ],
    position="hidden",
)
ui.theme()
page.run()
