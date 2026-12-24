"""ChaosCrypt : point d'entrée Streamlit. L'accueil mène à l'espace Image ou à l'espace Texte."""

import streamlit as st

from src import interface as ui

st.set_page_config(
    page_title="ChaosCrypt",
    page_icon=":material/layers:",
    layout="wide",
    initial_sidebar_state="expanded",
)

page = st.navigation(
    [
        st.Page("vues/accueil.py", title="ChaosCrypt", default=True),
        st.Page("vues/image.py", title="ChaosCrypt · Image", url_path="image"),
        st.Page("vues/texte.py", title="ChaosCrypt · Texte", url_path="texte"),
    ],
    position="hidden",
)
ui.theme()
page.run()
