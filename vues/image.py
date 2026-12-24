"""Espace Image : chiffrement d'images RGB par cartes chaotiques."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
from src import interface as ui
from src.imports import lire_cle
import math
import secrets
import sys
import threading
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.chaos import (
    ChaosElements,
    ChaosKey,
    analyser_sequence,
    analyser_vecteur,
    generer_elements,
    test_chi2_vecteurs,
    validate_key,
)
from src.cipher import chiffrer_image, dechiffrer_image
from src.metrics import (
    CANAUX,
    DIRECTIONS,
    analyser_correlations,
    analyser_differentiel_detail,
    analyser_entropie_rgb,
    analyser_espace_cles,
    analyser_positions_differentielles,
    analyser_sensibilite_cles,
    calcul_entropie,
    calcul_npcr_uaci,
    evaluer_reconstruction,
)
from src.samples import (
    EXTENSIONS,
    SAMPLE_NAMES,
    apercu,
    generate_sample_image,
    image_to_png_bytes,
    load_image_rgb,
)

DEFAULT_KEY = ChaosKey()


def init_session_state() -> None:
    """Initialise l'état de session Streamlit."""
    if "key_params" not in st.session_state:
        st.session_state.key_params = DEFAULT_KEY.to_dict()


def importer_cle():
    fichier = st.session_state.key_json_upload
    if fichier is None:
        return
    try:
        params = lire_cle(fichier.getvalue()).to_dict()
    except (ValueError, OverflowError, RecursionError) as err:
        st.session_state.message_import = f"Import refusé. {err}"
        return
    st.session_state.key_params = params
    for k, v in params.items():
        st.session_state[f"input_{k}"] = repr(v)
    st.session_state.message_import = "Les six paramètres ont été importés."


def parse_float_input(label: str, key_name: str, value: float, help_text: str) -> float:
    """Champ texte haute précision pour préserver les 14+ décimales float64."""
    if st.session_state.get(f"input_{key_name}") is None:
        st.session_state[f"input_{key_name}"] = repr(value)
    raw = st.text_input(
        label,
        key=f"input_{key_name}",
        help=help_text,
    )
    try:
        return float(raw.strip())
    except ValueError:
        st.sidebar.error(f"Valeur invalide pour {key_name}.")
        st.stop()


def render_sidebar() -> tuple[np.ndarray | None, str, ChaosKey]:
    """Affiche la barre latérale de configuration (image + clé secrète)."""
    with st.sidebar:
        ui.brand("Image source")
        mode = st.radio("Origine de l’image", ["Importer", "Exemple"], horizontal=True, label_visibility="collapsed")

    image_rgb: np.ndarray | None
    image_name: str
    if mode == "Importer":
        uploaded = st.sidebar.file_uploader(
            "Choisir n’importe quelle image",
            type=EXTENSIONS,
        )
        if uploaded is not None:
            try:
                image_rgb = charger_import(uploaded)
            except ValueError as err:
                # La barre latérale reste affichée en entier ; main() s'arrête ensuite.
                st.error(f"{uploaded.name} : {err}")
                image_rgb = None
            image_name = uploaded.name
        else:
            st.sidebar.info("Aucune image importée : utilisation de la mire de démonstration.")
            image_rgb = generate_sample_image(SAMPLE_NAMES[0])
            image_name = SAMPLE_NAMES[0]
    else:
        sample_choice = st.sidebar.selectbox("Image de démonstration", SAMPLE_NAMES, format_func=lambda s: s.split(" (")[0], label_visibility="collapsed")
        image_rgb = generate_sample_image(sample_choice)
        image_name = sample_choice

    st.sidebar.divider()
    with st.sidebar:
        ui.etiquette("02", "Clé secrète")
        st.caption("Conservez les six valeurs pour déchiffrer votre image.")

    col_btn1, col_btn2 = st.sidebar.columns(2)
    if col_btn1.button("↺ Défaut", width="stretch"):
        st.session_state.key_params = DEFAULT_KEY.to_dict()
        for k, v in st.session_state.key_params.items():
            st.session_state[f"input_{k}"] = repr(v)
        st.rerun()

    if col_btn2.button("Aléatoire", width="stretch"):
        rng = secrets.SystemRandom()
        new_key = {
            "x0": round(rng.uniform(0.05, 0.95), 14),
            "r": round(rng.uniform(3.57, 4.0), 14),
            "v0": round(rng.uniform(0.05, 0.95), 14),
            "q_tent": round(rng.uniform(0.1, 0.9), 14),
            "w0": round(rng.uniform(0.05, 0.95), 14),
            "p": round(rng.uniform(0.05, 0.45), 14),
        }
        st.session_state.key_params = new_key
        for k, v in new_key.items():
            st.session_state[f"input_{k}"] = repr(v)
        st.rerun()

    kp = st.session_state.key_params
    with st.sidebar.expander("Logistique", expanded=True):
        x0 = parse_float_input("x0 · Départ", "x0", kp["x0"], "Condition initiale de la carte logistique.  ]0, 1[")
        r = parse_float_input("r · Contrôle", "r", kp["r"], "Paramètre de contrôle (régime chaotique ≈ [3.57, 4]).  ]0, 4]")
    with st.sidebar.expander("Tente", expanded=False):
        v0 = parse_float_input("v0 · Départ", "v0", kp["v0"], "Condition initiale de la Skew Tent Map.  ]0, 1[")
        q_tent = parse_float_input("q · Seuil", "q_tent", kp["q_tent"], "Seuil d'asymétrie de la Skew Tent Map.  ]0, 1[")
    with st.sidebar.expander("PWLCM", expanded=False):
        w0 = parse_float_input("w0 · Départ", "w0", kp["w0"], "Condition initiale de la PWLCM.  ]0, 1[")
        p = parse_float_input("p · Seuil", "p", kp["p"], "Paramètre de contrôle de la PWLCM.  ]0, 0.5[")
    key = ChaosKey(x0=x0, r=r, v0=v0, q_tent=q_tent, w0=w0, p=p)
    st.session_state.key_params = key.to_dict()

    st.sidebar.divider()
    with st.sidebar.expander("Clé JSON · Import et export", expanded=True):
        st.caption("Le fichier JSON contient la clé en clair.")
        st.download_button(
            "Télécharger la clé JSON",
            data=json.dumps(key.to_dict(), indent=2),
            file_name="cle_projet8.json",
            mime="application/json",
            width="stretch",
        )
        st.file_uploader("Charger une clé JSON", type=["json"], key="key_json_upload",
                         on_change=importer_cle)
    if "message_import" in st.session_state:
        st.sidebar.info(st.session_state.pop("message_import"))

    st.sidebar.caption("Usage pédagogique · Utilisez des images non sensibles.")
    return image_rgb, image_name, key


def charger_import(fichier) -> np.ndarray:
    """Décode l'image importée une seule fois et signale une éventuelle réduction."""
    memo = st.session_state.get("image_importee")
    if memo is None or memo["id"] != fichier.file_id:
        infos: dict[str, Any] = {}
        image = load_image_rgb(fichier.getvalue(), infos=infos)
        memo = {"id": fichier.file_id, "image": image, "taille_origine": infos.get("taille_origine")}
        st.session_state.image_importee = memo
    image = memo["image"]
    if memo["taille_origine"]:
        largeur, hauteur = memo["taille_origine"]
        st.warning(
            f"Image réduite de {hauteur} × {largeur} à {image.shape[0]} × {image.shape[1]} pour tenir dans la "
            "mémoire du serveur. Le déchiffrement restitue exactement cette version réduite."
        )
    return image


def rendre_memoire() -> None:
    """Rend au système la mémoire libérée par les images précédentes, que Python garderait sinon."""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):  # système sans glibc
            pass


@st.cache_resource
def verrou_calcul() -> threading.Lock:
    return threading.Lock()


# Le résultat d'une grande image pèse environ 300 Mo. Le serveur n'en garde que deux, tous visiteurs
# confondus : au-delà, le plus ancien est oublié, puis recalculé si son visiteur revient.
@st.cache_resource(max_entries=2, ttl="10m", show_spinner=False)
def calculer_pipeline(empreinte: tuple, _image_rgb: np.ndarray, _key: ChaosKey) -> dict[str, Any]:
    with verrou_calcul():  # une image à la fois, pour ne pas additionner les pics de mémoire
        rendre_memoire()
        resultat = run_pipeline(_image_rgb, _key)
        rendre_memoire()
        return resultat


def pipeline_courant(image_rgb: np.ndarray, key: ChaosKey) -> dict[str, Any]:
    """Relance le chiffrement seulement si l'image ou la clé a changé."""
    empreinte = (image_rgb.shape, hashlib.sha256(image_rgb).hexdigest(), tuple(key.to_dict().values()))
    with st.spinner("Génération des séquences chaotiques, chiffrement et déchiffrement..."):
        return calculer_pipeline(empreinte, image_rgb, key)


def run_pipeline(image_rgb: np.ndarray, key: ChaosKey) -> dict[str, Any]:
    """Exécute la génération chaotique, le chiffrement et le déchiffrement."""
    elements = generer_elements(image_rgb.shape[0], image_rgb.shape[1], key)
    enc_res, _ = chiffrer_image(image_rgb, key=key, elements=elements)
    dec_res, _ = dechiffrer_image(enc_res.encrypted_image, key=key, elements=elements)
    rec_metrics = evaluer_reconstruction(image_rgb, dec_res.decrypted_image)
    return {
        "elements": elements,
        "enc": enc_res,
        "dec": dec_res,
        "rec": rec_metrics,
        "png_chiffre": image_to_png_bytes(enc_res.encrypted_image),
        "png_dechiffre": image_to_png_bytes(dec_res.decrypted_image),
    }


def render_tab_encrypt(image_rgb: np.ndarray, image_name: str, pipeline: dict[str, Any]) -> None:
    """Onglet 1 : Chiffrement uniquement (image originale -> image chiffrée)."""
    enc = pipeline["enc"]
    h, w, _ = image_rgb.shape

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dimensions", f"{h} × {w}")
    m2.metric("Octets RGB", f"{3 * h * w:,}".replace(",", " "))
    m3.metric("IV calculé", str(enc.iv))
    m4.metric("Chiffrement", f"{enc.elapsed_ms:.1f} ms")

    ui.pair(image_rgb, enc.encrypted_image, image_name)
    c1, c2 = st.columns(2)
    c1.caption("Gardez le PNG intact. Une conversion en JPEG peut empêcher la restitution exacte.")
    c2.download_button("Télécharger le PNG chiffré", pipeline["png_chiffre"],
                       "image_chiffree.png", "image/png", type="primary", width="stretch")


def render_tab_decrypt(key: ChaosKey, pipeline: dict[str, Any]) -> None:
    """Onglet 2 : Déchiffrement uniquement (session en cours ou fichier PNG chiffré importé)."""
    source_dec = st.radio(
        "Source de l'image chiffrée à déchiffrer",
        ["Image chiffrée de la session en cours", "Importer une image chiffrée (.png)"],
        horizontal=True,
    )

    if source_dec == "Image chiffrée de la session en cours":
        enc = pipeline["enc"]
        dec = pipeline["dec"]
        rec = pipeline["rec"]
        psnr_val = rec["PSNR (dB)"]
        psnr_str = "∞" if math.isinf(psnr_val) else f"{psnr_val:.2f}"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("IV recalculé", str(dec.iv_recomputed))
        m2.metric("Déchiffrement", f"{dec.elapsed_ms:.1f} ms")
        m3.metric("MSE / PSNR", f"{rec['MSE']:.1f} / {psnr_str}")
        m4.metric("Reconstruction", f"{rec['Reconstruction (%)']:.2f} %")

        ui.pair(enc.encrypted_image, dec.decrypted_image, "Session en cours", True)
        st.download_button("Télécharger le PNG déchiffré", pipeline["png_dechiffre"],
                           "image_dechiffree.png", "image/png", type="primary")
    else:
        st.write(
            "Importez une image chiffrée au format **PNG** ; le déchiffrement utilise "
            "les 6 paramètres de la clé configurés dans la barre latérale."
        )
        up_cipher = st.file_uploader("Image chiffrée (.png)", type=["png"], key="independent_dec_upload")
        if up_cipher is not None:
            try:
                cipher_arr = load_image_rgb(up_cipher.getvalue(), cipher=True)
                # Mêmes dimensions et même clé : les séquences déjà calculées conviennent.
                meme_taille = cipher_arr.shape == pipeline["enc"].encrypted_image.shape
                dec_ind, _ = dechiffrer_image(
                    cipher_arr, key=key, elements=pipeline["elements"] if meme_taille else None
                )
            except ValueError as err:
                st.error(f"Impossible de déchiffrer l'image : {err}")
            else:
                m1, m2, m3 = st.columns(3)
                m1.metric("Dimensions", f"{cipher_arr.shape[0]} × {cipher_arr.shape[1]}")
                m2.metric("IV recalculé", str(dec_ind.iv_recomputed))
                m3.metric("Déchiffrement", f"{dec_ind.elapsed_ms:.1f} ms")

                col_a, col_b = st.columns(2)
                col_a.image(apercu(cipher_arr), caption="Image chiffrée importée", width="stretch")
                col_b.image(
                    apercu(dec_ind.decrypted_image),
                    caption="Image déchiffrée",
                    width="stretch",
                )
                col_b.download_button(
                    "Télécharger l'image déchiffrée (PNG)",
                    data=image_to_png_bytes(dec_ind.decrypted_image),
                    file_name="resultat_dechiffre.png",
                    mime="image/png",
                    width="stretch",
                )


def render_tab_chaos(elements: ChaosElements) -> None:
    """Onglet 2 : Cartes chaotiques, vecteurs AL/BL/CL, permutations et S-Box."""
    st.subheader("Séquences chaotiques (Logistic Map, Skew Tent Map, PWLCM)")
    df_seq = pd.DataFrame(
        [
            analyser_sequence(elements.u, "Logistic Map (u)"),
            analyser_sequence(elements.v, "Skew Tent Map (v)"),
            analyser_sequence(elements.w, "PWLCM (w)"),
        ]
    )
    st.dataframe(df_seq.round(6), width="stretch", hide_index=True)
    if len(elements.AL) > len(elements.u):
        st.caption(f"Grande image : analyses de cet onglet limitées aux {len(elements.u):,} premières valeurs.".replace(",", " "))

    n_plot = min(1000, len(elements.u))
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    seqs = [elements.u, elements.v, elements.w]
    noms = ["Logistic Map", "Skew Tent Map", "PWLCM"]
    couleurs = ["#38bdf8", "#34d399", "#fb923c"]

    for col, (seq, nom, color) in enumerate(zip(seqs, noms, couleurs)):
        axes[0, col].plot(seq[:n_plot], linewidth=0.8, color=color)
        axes[0, col].set_title(f"{nom} ({n_plot} itérations)")
        axes[0, col].set_xlabel("Itération n")
        axes[0, col].set_ylabel("Valeur")
        axes[0, col].grid(alpha=0.2)

        n_ret = min(4000, len(seq) - 1)
        axes[1, col].scatter(seq[:n_ret], seq[1 : n_ret + 1], s=2, alpha=0.45, color=color)
        axes[1, col].set_title(f"Diagramme de retour {nom}")
        axes[1, col].set_xlabel("s(n)")
        axes[1, col].set_ylabel("s(n+1)")
        axes[1, col].set_xlim(0, 1)
        axes[1, col].set_ylim(0, 1)
        axes[1, col].grid(alpha=0.2)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Vecteurs pseudo-aléatoires AL, BL, CL et test du Khi-deux")
    c_left, c_right = st.columns(2)
    df_vec = pd.DataFrame(
        [
            analyser_vecteur(elements.AL, "AL"),
            analyser_vecteur(elements.BL, "BL"),
            analyser_vecteur(elements.CL, "CL"),
        ]
    )
    c_left.dataframe(df_vec.round(6), width="stretch", hide_index=True)
    df_chi2 = test_chi2_vecteurs(elements)
    c_right.dataframe(df_chi2.round(6), width="stretch", hide_index=True)

    st.caption(
        f"Vecteur de contrôle C : {len(elements.C)} éléments · "
        f"Proportion de 1 = {np.mean(elements.C) * 100:.2f} % · Proportion de 0 = {(1 - np.mean(elements.C)) * 100:.2f} %"
    )

    st.subheader("Permutations P1, P2 et Matrices S-Box (256 × 256)")
    col_p1, col_p2 = st.columns(2)
    hamming_p = int(np.count_nonzero(elements.P1 != elements.P2))
    col_p1.write(
        f"**P1 vs P2** : bijectivité vérifiée (`256` valeurs distinctes), "
        f"positions différentes = `{hamming_p}/256` ({hamming_p / 256 * 100:.2f} %)."
    )
    sb1_distinct = len(np.unique(elements.SB1, axis=0))
    sb2_distinct = len(np.unique(elements.SB2, axis=0))
    col_p2.write(
        f"**S-Box** : SB1 = `{sb1_distinct}/256` lignes distinctes (H = {calcul_entropie(elements.SB1):.4f} bits) · "
        f"SB2 = `{sb2_distinct}/256` lignes distinctes (H = {calcul_entropie(elements.SB2):.4f} bits)."
    )

    fig_sb, axes_sb = plt.subplots(1, 2, figsize=(12, 4.5))
    im1 = axes_sb[0].imshow(elements.SB1, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes_sb[0].set_title("Matrice de substitution SB1")
    fig_sb.colorbar(im1, ax=axes_sb[0])

    im2 = axes_sb[1].imshow(elements.SB2, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes_sb[1].set_title("Matrice de substitution SB2")
    fig_sb.colorbar(im2, ax=axes_sb[1])

    plt.tight_layout()
    st.pyplot(fig_sb)
    plt.close(fig_sb)


def render_tab_stats(image_rgb: np.ndarray, encrypted_rgb: np.ndarray) -> None:
    """Onglet 3 : Entropie de Shannon, histogrammes RGB et corrélations H/V/D."""
    st.subheader("Entropie de Shannon par canal RGB")
    df_ent = analyser_entropie_rgb(image_rgb, encrypted_rgb)
    st.dataframe(df_ent.round(6), width="stretch", hide_index=True)

    st.subheader("Comparaison des histogrammes RGB")
    fig_h, axes_h = plt.subplots(2, 3, figsize=(15, 7))
    colors = ["#ef4444", "#22c55e", "#3b82f6"]
    for row, (titre, img) in enumerate([("Originale", image_rgb), ("Chiffrée", encrypted_rgb)]):
        for col, (nom_c, color) in enumerate(zip(CANAUX, colors)):
            ax = axes_h[row, col]
            ax.bar(np.arange(256) + 0.5, np.bincount(img[:, :, col].ravel(), minlength=256), width=1, color=color, alpha=0.85)
            ax.axhline(img.shape[0] * img.shape[1] / 256.0, color="white", linestyle="--", linewidth=1)
            ax.set_title(f"{titre} - Canal {nom_c}")
            ax.set_xlim(0, 255)
            ax.grid(alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig_h)
    plt.close(fig_h)

    st.subheader("Corrélation entre pixels adjacents (3000 paires par série)")
    df_corr, samples_plot = analyser_correlations(image_rgb, encrypted_rgb)
    st.dataframe(df_corr.round(6), width="stretch", hide_index=True)

    direction_plot = st.selectbox("Nuages de points par direction", DIRECTIONS)
    fig_c, axes_c = plt.subplots(2, 3, figsize=(15, 7))
    for col, (canal, color) in enumerate(zip(CANAUX, colors)):
        xo, yo, xc, yc = samples_plot[(direction_plot, canal)]
        axes_c[0, col].scatter(xo, yo, s=3, alpha=0.35, color=color)
        axes_c[0, col].set_title(f"Originale · {direction_plot} · {canal}")
        axes_c[0, col].set_xlim(0, 255)
        axes_c[0, col].set_ylim(0, 255)
        axes_c[0, col].grid(alpha=0.2)

        axes_c[1, col].scatter(xc, yc, s=3, alpha=0.35, color=color)
        axes_c[1, col].set_title(f"Chiffrée · {direction_plot} · {canal}")
        axes_c[1, col].set_xlim(0, 255)
        axes_c[1, col].set_ylim(0, 255)
        axes_c[1, col].grid(alpha=0.2)

    plt.tight_layout()
    st.pyplot(fig_c)
    plt.close(fig_c)


def render_tab_differential(
    image_rgb: np.ndarray,
    encrypted_rgb: np.ndarray,
    iv_original: int,
    elements: ChaosElements,
    key: ChaosKey,
) -> None:
    """Onglet 4 : NPCR/UACI, sensibilité aux paramètres secrets et espace des clés."""
    h, w, _ = image_rgb.shape
    max_pixel = h * w - 1

    st.subheader("Analyse différentielle (NPCR & UACI)")
    col1, col2, col3 = st.columns(3)
    pix_idx = col1.number_input("Indice du pixel modifié", min_value=0, max_value=max_pixel, value=max_pixel, step=1)
    chan_label = col2.selectbox("Canal modifié", ["B (2)", "R (0)", "G (1)"])
    chan_idx = {"R (0)": 0, "G (1)": 1, "B (2)": 2}[chan_label]
    bit_idx = col3.slider("Bit modifié (0 = LSB, 7 = MSB)", min_value=0, max_value=7, value=0)

    df_diff, diff_map, _ = analyser_differentiel_detail(
        image_rgb,
        encrypted_rgb,
        iv_original,
        elements,
        pixel_index=int(pix_idx),
        channel_index=chan_idx,
        bit_index=int(bit_idx),
    )

    c_tab, c_img = st.columns([2, 1])
    c_tab.dataframe(df_diff.round(6), width="stretch", hide_index=True)
    c_tab.caption("Références théoriques : NPCR ≈ 99.609375 % · UACI ≈ 33.463542 %.")
    c_img.image(apercu(diff_map), caption="Carte des différences absolues |C1 - C2|", width="stretch")

    with st.expander("Comparaison par position (Premier pixel / Pixel central / Dernier pixel)"):
        df_pos = analyser_positions_differentielles(image_rgb, encrypted_rgb, elements)
        st.dataframe(df_pos.round(6), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Sensibilité aux paramètres de la clé")
    delta_raw = st.text_input("Perturbation δ appliquée à chaque paramètre", value="1e-14")
    try:
        delta_val = float(delta_raw)
    except ValueError:
        delta_val = 1e-14
        st.warning("Valeur δ invalide, utilisation de 1e-14.")

    if st.button("Lancer l'analyse de sensibilité sur les 6 paramètres"):
        with st.spinner("Calcul des déchiffrements avec clés perturbées..."):
            df_sens, wrong_imgs = analyser_sensibilite_cles(image_rgb, encrypted_rgb, key, delta=delta_val)
        st.dataframe(df_sens, width="stretch", hide_index=True)

        if wrong_imgs:
            cols = st.columns(min(3, len(wrong_imgs)))
            for idx, (param_name, wrong_img) in enumerate(wrong_imgs.items()):
                cols[idx % len(cols)].image(
                    wrong_img,
                    caption=f"Mauvaise clé : {param_name} (+δ)",
                    width="stretch",
                )

    st.divider()
    st.subheader("Espace des clés nominal (résolution 10⁻¹⁴)")
    df_ks = analyser_espace_cles(precision_exp=14)
    st.dataframe(df_ks.round(3), width="stretch", hide_index=True)


def render_tab_batch_and_limits(key: ChaosKey) -> None:
    """Onglet 5 : Validation multi-images, exports et limites scientifiques."""
    st.subheader("Validation expérimentale multi-images")
    uploaded_many = st.file_uploader(
        "Importer plusieurs images pour le tableau comparatif (ex: Lena, Baboon, Peppers, Couple, Female)",
        type=EXTENSIONS,
        accept_multiple_files=True,
        key="batch_upload",
    )

    use_builtin = st.checkbox("Utiliser les 3 images de démonstration intégrées si aucun fichier n'est importé", value=True)

    items: list[tuple[str, Callable[[], np.ndarray]]] = []
    if uploaded_many:
        # Décodage au moment du calcul : une seule image en mémoire à la fois.
        items = [(f.name, lambda f=f: load_image_rgb(f.getvalue())) for f in uploaded_many]
    elif use_builtin:
        items = [(name, lambda name=name: generate_sample_image(name)) for name in SAMPLE_NAMES]

    if items and st.button("Exécuter le benchmark multi-images"):
        rows = []
        progress = st.progress(0)
        for idx, (name, charger) in enumerate(items):
            try:
                img = charger()
            except ValueError as err:
                st.warning(f"{name} : {err}")
                continue
            enc_res, elems = chiffrer_image(img, key=key)
            dec_res, _ = dechiffrer_image(enc_res.encrypted_image, key=key, elements=elems)
            rec = evaluer_reconstruction(img, dec_res.decrypted_image)

            # Test différentiel sur le dernier pixel (bit 0 du canal B)
            x_mod = img.reshape(-1).copy()
            x_mod[-1] ^= np.uint8(1)
            enc_mod, _ = chiffrer_image(x_mod.reshape(img.shape), elements=elems)
            npcr, uaci = calcul_npcr_uaci(enc_res.encrypted_image, enc_mod.encrypted_image)
            df_corr, _ = analyser_correlations(img, enc_res.encrypted_image)

            rows.append(
                {
                    "Image": name,
                    "Dimensions": f"{img.shape[0]}×{img.shape[1]}",
                    "IV": enc_res.iv,
                    "Entropie R": calcul_entropie(enc_res.encrypted_image[:, :, 0]),
                    "Entropie G": calcul_entropie(enc_res.encrypted_image[:, :, 1]),
                    "Entropie B": calcul_entropie(enc_res.encrypted_image[:, :, 2]),
                    "Corrélation |r| moy.": float(df_corr["Corrélation chiffrée"].abs().mean()),
                    "NPCR (%)": npcr,
                    "UACI (%)": uaci,
                    "MSE": rec["MSE"],
                    "Reconstruction (%)": rec["Reconstruction (%)"],
                    "Chiffrement (ms)": enc_res.elapsed_ms,
                    "Déchiffrement (ms)": dec_res.elapsed_ms,
                }
            )
            progress.progress((idx + 1) / len(items))

        progress.empty()
        if not rows:
            return
        df_batch = pd.DataFrame(rows)
        st.dataframe(df_batch.round(6), width="stretch", hide_index=True)

        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button(
            "Exporter le benchmark (CSV)",
            data=df_batch.to_csv(index=False).encode("utf-8"),
            file_name="benchmark_projet8.csv",
            mime="text/csv",
            width="stretch",
        )
        c_dl2.download_button(
            "Exporter le benchmark (JSON)",
            data=df_batch.to_json(orient="records", indent=2).encode("utf-8"),
            file_name="benchmark_projet8.json",
            mime="application/json",
            width="stretch",
        )

    st.divider()
    st.subheader("Discussion et limites scientifiques (Partie 10 du notebook)")
    st.markdown(
        """
- **Précision numérique finie (`float64`)** : les orbites chaotiques en virgule flottante peuvent présenter des cycles périodiques ou une dégénérescence réduisant l'espace effectif des clés.
- **Structure des S-Box** : chaque ligne de `SB1` et `SB2` est un décalage circulaire de `P1` et `P2`. Cela garantit la bijectivité mais introduit une dépendance structurelle entre lignes.
- **Sensibilité non uniforme à `v0`** : `v0` intervient via `BL` dans la construction de `SB2` (lorsque `C(k) = 1`), produisant un taux d'erreur proche de 50 % lors d'une mauvaise clé sur `v0` seul, contre > 99 % pour `x0`, `w0` et `p`.
- **Limites de l'IV** : `IV` ne prend que 256 valeurs (`mod 256`) ; deux images modifiées produisant le même `IV` ne propagent pas la modification vers les composantes antérieures au pixel modifié.
- **Portée pédagogique** : une entropie proche de 8 bits, une corrélation proche de 0 et un NPCR élevé ne constituent pas une preuve formelle de sécurité cryptographique.
        """
    )


def main() -> None:
    init_session_state()
    ui.header("Chiffrement d’images RGB", "Trois cartes chaotiques · Deux permutations · Deux S-Box")
    image_rgb, image_name, key = render_sidebar()
    if image_rgb is None:
        st.stop()

    try:
        validate_key(key)
    except ValueError as err:
        st.error(f"Paramètres de clé invalides : {err}")
        st.stop()

    if 3 * image_rgb.shape[0] * image_rgb.shape[1] < 256:
        st.error("L'image doit contenir au moins 86 pixels (3 × N × M ≥ 256).")
        st.stop()

    pipeline = pipeline_courant(image_rgb, key)

    tabs = st.tabs(["Chiffrer", "Déchiffrer", "Cartes et S-Box", "Statistiques", "Sensibilité", "Multi-images"], on_change="rerun")

    if tabs[0].open:
        with tabs[0]:
            render_tab_encrypt(image_rgb, image_name, pipeline)
    if tabs[1].open:
        with tabs[1]:
            render_tab_decrypt(key, pipeline)
    if tabs[2].open:
        with tabs[2]:
            render_tab_chaos(pipeline["elements"])
    if tabs[3].open:
        with tabs[3]:
            render_tab_stats(image_rgb, pipeline["enc"].encrypted_image)
    if tabs[4].open:
        with tabs[4]:
            render_tab_differential(
                image_rgb,
                pipeline["enc"].encrypted_image,
                pipeline["enc"].iv,
                pipeline["elements"],
                key,
            )
    if tabs[5].open:
        with tabs[5]:
            render_tab_batch_and_limits(key)


main()
