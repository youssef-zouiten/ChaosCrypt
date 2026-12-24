"""Espace Texte : chiffrement et déchiffrement avec les méthodes du cours."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Callable

import pandas as pd
import streamlit as st

from src import interface as ui
from src import texte as t

FICHES = {
    "César": ("Historique", "28 à 30", r"C = (P + k) \bmod 26 \qquad P = (C - k) \bmod 26",
              "Chaque lettre est décalée de k positions. Il n'y a que 26 clés : elles se testent toutes à la main."),
    "Affine": ("Historique", "31 à 34", r"C = (aP + b) \bmod 26 \qquad P = a^{-1}(C - b) \bmod 26",
               "a doit être premier avec 26, sinon deux lettres auraient le même chiffré. Il reste 312 clés possibles."),
    "Vigenère": ("Historique", "35 à 39", r"C_i = (P_i + K_i) \bmod 26 \qquad P_i = (C_i - K_i) \bmod 26",
                 "La clé est répétée : une même lettre peut donner des chiffrés différents, contrairement à César."),
    "Hill": ("Historique", "40 à 44", r"C = KP \bmod 26 \qquad P = K^{-1}C \bmod 26",
             "Les lettres sont chiffrées par blocs. Le déterminant de K doit être premier avec 26."),
    "Feistel": ("Pédagogique", "54 et 55", r"L_i = R_{i-1} \qquad R_i = L_{i-1} \oplus F(R_{i-1}, K_i)",
                "Blocs de 16 bits et 4 tours, avec F(R, k) = (R ⊕ k) ⋘ 3. Pour déchiffrer, on prend les sous-clés dans "
                "l'ordre inverse. F et les sous-clés sont simplifiées, comme dans le notebook : le cours ne les fixe pas."),
    "DES": ("Obsolète", "56 à 82", r"L_i = R_{i-1} \qquad R_i = L_{i-1} \oplus f(R_{i-1}, K_i), \quad 1 \le i \le 16",
            "Blocs de 64 bits et 16 tours. La clé compte 64 bits, dont 56 utiles et 8 de parité : c'est trop court aujourd'hui."),
    "3DES": ("Obsolète", "8 et 47", r"C = E_{K_3}(D_{K_2}(E_{K_1}(P)))",
             "DES appliqué trois fois : chiffrement, déchiffrement, chiffrement. Le cours le cite sans le détailler."),
    "AES": ("Moderne", "83 à 104", r"\text{SubBytes} \to \text{ShiftRows} \to \text{MixColumns} \to \text{AddRoundKey}",
            "Blocs de 128 bits, avec 10, 12 ou 14 tours selon la clé (128, 192 ou 256 bits). C'est le standard actuel."),
    "RSA": ("Moderne", "106 à 118", r"n = pq \qquad ed \equiv 1 \pmod{\varphi(n)} \qquad C = M^e \bmod n \qquad M = C^d \bmod n",
            "La clé publique chiffre, la clé privée déchiffre. La sécurité repose sur la difficulté de factoriser n."),
}
EXEMPLES = {"César": "RENDEZ VOUS DEMAIN MIDI", "Affine": "HELLO", "Vigenère": "SALUT", "Hill": "HI", "RSA": "CALCUL"}
CLES_EXEMPLE = {"DES": "MasterSI", "3DES": "MasterSIE-Meknes", "AES": "MasterSIE-Meknes"}


@dataclass
class Reglage:
    """Clé choisie et opérations prêtes à l'emploi. `parametres` sert à repérer un résultat périmé."""

    parametres: tuple
    chiffrer: Callable
    dechiffrer: Callable | None  # None si la clé privée manque
    attendu: Callable[[str], str] = lambda x: x  # ce que doit redonner le déchiffrement
    etapes: Callable | None = None
    binaire: bool = False


def tableau(lignes: list[dict]) -> None:
    st.dataframe(pd.DataFrame(lignes), width="stretch", hide_index=True)


# --- Réglages de chaque méthode ---


def etapes_lettres(cle_du_rang: Callable[[int], str]) -> Callable:
    def afficher(entree: str, sortie: str) -> None:
        paires = [(x, y) for x, y in zip(t.normaliser(entree), sortie) if x in t.ALPHABET][:12]
        tableau([
            {"Entrée": x, "Valeur": t.ALPHABET.index(x), "Clé": cle_du_rang(i), "Résultat": t.ALPHABET.index(y), "Sortie": y}
            for i, (x, y) in enumerate(paires)
        ])
    return afficher


def regler_cesar() -> Reglage:
    k = st.number_input("k · Décalage", 0, 25, 3)
    return Reglage((k,), lambda x: t.chiffrer_cesar(x, k), lambda x: t.dechiffrer_cesar(x, k),
                   t.normaliser, etapes_lettres(lambda _: str(k)))


def regler_affine() -> Reglage:
    a = st.selectbox("a · Multiplicateur", [x for x in range(26) if t.pgcd(x, 26) == 1], index=2,
                     help="Seules les 12 valeurs premières avec 26 sont proposées.")
    b = st.number_input("b · Décalage", 0, 25, 8)
    st.caption(f"Inverse de a modulo 26 : {t.inverse_modulaire(a, 26)}")
    return Reglage((a, b), lambda x: t.chiffrer_affine(x, a, b), lambda x: t.dechiffrer_affine(x, a, b),
                   t.normaliser, etapes_lettres(lambda _: f"({a}, {b})"))


def regler_vigenere() -> Reglage:
    cle = st.text_input("Mot-clé", "CLEF")
    lettres = t.lettres_seules(cle)
    if not lettres:
        raise ValueError("La clé doit contenir au moins une lettre.")
    return Reglage((lettres,), lambda x: t.chiffrer_vigenere(x, cle), lambda x: t.dechiffrer_vigenere(x, cle),
                   t.normaliser, etapes_lettres(lambda i: f"{lettres[i % len(lettres)]} = {t.ALPHABET.index(lettres[i % len(lettres)])}"))


def regler_hill() -> Reglage:
    taille = st.radio("Taille de la matrice", [2, 3], format_func=lambda n: f"{n} × {n}", horizontal=True)
    depart = {2: [[3, 3], [2, 5]], 3: [[6, 24, 1], [13, 16, 10], [20, 17, 15]]}[taille]
    k = []
    for i in range(taille):
        colonnes = st.columns(taille)
        k.append([int(colonnes[j].number_input(f"K{i + 1}{j + 1}", 0, 25, depart[i][j], key=f"hill{taille}{i}{j}"))
                  for j in range(taille)])
    inverse = t.inverse_matrice_modulaire(k, 26)

    def etapes(entree: str, sortie: str) -> None:
        latex = lambda m: r"\begin{pmatrix}" + r"\\".join("&".join(map(str, l)) for l in m) + r"\end{pmatrix}"
        st.latex(rf"\det(K) \equiv {t.determinant(k) % 26} \pmod{{26}} \qquad K = {latex(k)} \qquad K^{{-1}} = {latex(inverse)}")
        lettres = t.lettres_seules(entree)
        lettres += "X" * (-len(lettres) % taille)
        valeurs = lambda bloc: ", ".join(str(t.ALPHABET.index(c)) for c in bloc)
        tableau([
            {"Bloc d'entrée": lettres[i : i + taille], "Vecteur": valeurs(lettres[i : i + taille]),
             "Vecteur résultat": valeurs(sortie[i : i + taille]), "Bloc de sortie": sortie[i : i + taille]}
            for i in range(0, min(len(lettres), 6 * taille), taille)
        ])

    def attendu(clair: str) -> str:
        lettres = t.lettres_seules(clair)
        return lettres + "X" * (-len(lettres) % taille)

    return Reglage((str(k),), lambda x: t.chiffrer_hill(x, k), lambda x: t.dechiffrer_hill(x, k), attendu, etapes)


def regler_feistel() -> Reglage:
    cle = st.text_input("Clé", "msie", help="Seuls les 4 premiers octets servent. Une clé plus courte est répétée.")
    sous_cles = t.sous_cles_feistel(cle)

    def etapes(entree, sortie) -> None:
        bits = lambda x: format(x, "08b")
        if isinstance(entree, str):
            valeurs = t.tours_feistel(t.pad(entree.encode("utf-8"), 2)[:2], sous_cles)
            indices = range(len(valeurs))
        else:
            valeurs = t.tours_inverses_feistel(entree[:2], sous_cles)
            indices = range(len(valeurs) - 1, -1, -1)
        lignes = []
        for rang, (i, (gauche, droite)) in enumerate(zip(indices, valeurs)):
            ligne = {"i": i, "Sous-clé": "", "F": "", "Lᵢ": bits(gauche), "Rᵢ": bits(droite)}
            if rang:
                numero = max(i, indices[rang - 1])  # tour parcouru, dans un sens ou dans l'autre
                k = sous_cles[numero - 1]
                # L'entrée de F est la moitié commune aux deux états : R(i-1) = L(i).
                commune = gauche if isinstance(entree, str) else droite
                ligne |= {"Sous-clé": f"k{numero} = {bits(k)}", "F": bits(t.fonction_F(commune, k))}
            lignes.append(ligne)
        st.caption("Premier bloc de 2 octets, en binaire.")
        tableau(lignes)

    return Reglage((cle,), lambda x: t.chiffrer_feistel(x, cle), lambda x: t.dechiffrer_feistel(x, cle),
                   etapes=etapes, binaire=True)


def regler_blocs(algorithme: str) -> Reglage:
    champ, champ_format, champ_taille = f"cle_{algorithme}", f"format_{algorithme}", f"taille_{algorithme}"

    def nouvelle_cle() -> None:
        taille = st.session_state.get(champ_taille, t.TAILLES_CLE[algorithme][0])
        st.session_state[champ] = t.get_random_bytes(taille).hex()
        st.session_state[champ_format] = "Hexadécimal"

    tailles = t.TAILLES_CLE[algorithme]
    taille = tailles[0]
    if len(tailles) > 1:
        taille = st.selectbox("Taille de la clé", tailles, key=champ_taille, on_change=nouvelle_cle,
                              format_func=lambda n: f"{n} octets ({8 * n} bits)")
    st.session_state.setdefault(champ, CLES_EXEMPLE[algorithme])
    st.session_state.setdefault(champ_format, "Texte")
    format_cle = st.radio("Format de la clé", ["Texte", "Hexadécimal"], key=champ_format, horizontal=True)
    saisie = st.text_input("Clé", key=champ)
    st.button("Générer une clé aléatoire", on_click=nouvelle_cle, width="stretch")
    mode = st.radio("Mode", ["CBC", "ECB"], horizontal=True,
                    help="CBC ajoute un vecteur d'initialisation (IV) aléatoire. En ECB, deux blocs identiques donnent "
                         "le même chiffré : à réserver aux exercices.")
    if format_cle == "Texte":
        cle = saisie.encode("utf-8")
    else:
        try:
            cle = bytes.fromhex(saisie)
        except ValueError as err:
            raise ValueError("La clé n'est pas en hexadécimal : utilisez seulement 0 à 9 et A à F.") from err
    if len(cle) != taille:
        raise ValueError(f"La clé fait {len(cle)} octets : il en faut {taille}.")
    chiffrer, dechiffrer = {"DES": (t.chiffrer_des, t.dechiffrer_des), "3DES": (t.chiffrer_3des, t.dechiffrer_3des),
                            "AES": (t.chiffrer_aes, t.dechiffrer_aes)}[algorithme]
    chiffrer("", cle, "ECB")  # signale tout de suite une clé 3DES refusée
    bloc = 16 if algorithme == "AES" else 8

    def etapes(entree, sortie) -> None:
        clair, chiffre = (entree, sortie) if isinstance(entree, str) else (sortie, entree)
        octets = len(clair.encode("utf-8"))
        remplissage = bloc - octets % bloc
        corps = chiffre[bloc:] if mode == "CBC" else chiffre
        lignes = [("Texte en UTF-8", f"{octets} octets"), ("Remplissage PKCS#7", f"{remplissage} octets"),
                  ("Blocs chiffrés", f"{len(corps) // bloc} blocs de {8 * bloc} bits")]
        if mode == "CBC":
            lignes.append(("IV, placé en tête du résultat", chiffre[:bloc].hex()))
        lignes.append(("Premier bloc chiffré", corps[:bloc].hex()))
        tableau([{"Étape": a, "Valeur": b} for a, b in lignes])

    return Reglage((cle, mode), lambda x: chiffrer(x, cle, mode), lambda x: dechiffrer(x, cle, mode),
                   etapes=etapes, binaire=True)


def regler_rsa() -> Reglage:
    if st.radio("Version", ["Exemple du cours", "RSA-OAEP"], horizontal=True) == "RSA-OAEP":
        return regler_rsa_oaep()
    p = int(st.number_input("p · Premier nombre premier", 2, 1_000_000, 3))
    q = int(st.number_input("q · Second nombre premier", 2, 1_000_000, 11))
    e_choisi = st.text_input("e · Exposant public (facultatif)", help="Vide : le plus petit entier convenable est choisi.").strip()
    if e_choisi and not (e_choisi.isascii() and e_choisi.isdigit() and len(e_choisi) < 15):
        raise ValueError("e doit être un nombre entier positif.")
    cles = t.generer_cles_rsa(p, q, int(e_choisi) if e_choisi else None)
    n, e, d = cles["n"], cles["e"], cles["d"]
    st.caption(f"Clé publique : (e = {e}, n = {n})  \nClé privée : (d = {d}, n = {n})")

    def etapes(entree: str, sortie: str) -> None:
        st.latex(rf"n = {p} \times {q} = {n} \qquad \varphi(n) = {cles['phi']} \qquad e = {e} \qquad d = {d}")
        blocs = entree.split() if " ".join(entree.split()).replace(" ", "").isdigit() else None
        if blocs:
            tableau([{"C": c, "M = Cᵈ mod n": t.ALPHABET.index(m) + 1, "Lettre": m} for c, m in list(zip(blocs, sortie))[:12]])
        else:
            lettres = t.lettres_seules(entree)
            tableau([{"Lettre": m, "M": t.ALPHABET.index(m) + 1, "C = Mᵉ mod n": c} for m, c in list(zip(lettres, sortie.split()))[:12]])

    st.caption("Codage du cours : A = 01 … Z = 26, lettre par lettre. Chaque lettre a toujours le même chiffré : cette version n'est pas sûre.")
    return Reglage((n, e, d), lambda x: t.chiffrer_rsa(x, (e, n)), lambda x: t.dechiffrer_rsa(x, (d, n)),
                   t.lettres_seules, etapes)


def regler_rsa_oaep() -> Reglage:
    memo = st.session_state.setdefault("cles_oaep", {"publique": "", "privee": ""})
    if st.button("Générer une paire de clés (2048 bits)", width="stretch"):
        with st.spinner("Génération des clés..."):
            memo["publique"], memo["privee"] = t.generer_cles_rsa_oaep()
        st.session_state.pem_publique, st.session_state.pem_privee = memo["publique"], memo["privee"]
    # Les champs disparaissent quand on change de méthode : la copie évite de perdre la clé privée.
    st.session_state.setdefault("pem_publique", memo["publique"])
    st.session_state.setdefault("pem_privee", memo["privee"])
    publique = memo["publique"] = st.text_area("Clé publique (PEM)", key="pem_publique", height=110)
    privee = memo["privee"] = st.text_area("Clé privée (PEM)", key="pem_privee", height=110)
    if privee.strip():
        st.download_button("Télécharger la clé privée", privee, "cle_privee.pem", "application/x-pem-file", width="stretch")
        st.caption("Sans la clé privée, le texte chiffré est perdu. Ne la partagez pas.")
    if not publique.strip() and not privee.strip():
        raise ValueError("Générez une paire de clés, ou collez une clé existante.")
    return Reglage((publique, privee), lambda x: t.chiffrer_rsa_oaep(x, publique),
                   (lambda x: t.dechiffrer_rsa_oaep(x, privee)) if privee.strip() else None, binaire=True)


REGLAGES = {"César": regler_cesar, "Affine": regler_affine, "Vigenère": regler_vigenere, "Hill": regler_hill,
            "Feistel": regler_feistel, "DES": lambda: regler_blocs("DES"), "3DES": lambda: regler_blocs("3DES"),
            "AES": lambda: regler_blocs("AES"), "RSA": regler_rsa}


# --- Page ---


def coder(donnees: bytes, format_sortie: str) -> str:
    return base64.b64encode(donnees).decode() if format_sortie == "Base64" else donnees.hex()


def decoder(saisie: str, format_sortie: str) -> bytes:
    compact = "".join(saisie.split())
    try:
        return base64.b64decode(compact, validate=True) if format_sortie == "Base64" else bytes.fromhex(compact)
    except ValueError as err:
        raise ValueError(f"Le texte à déchiffrer n'est pas en {format_sortie}. Vérifiez le format choisi.") from err


def executer(reglage: Reglage, texte: str, chiffrement: bool, format_sortie: str) -> dict:
    """Effectue l'opération et, pour un chiffrement, vérifie que le déchiffrement redonne le texte."""
    if chiffrement:
        brut = reglage.chiffrer(texte)
        verification = None
        if reglage.dechiffrer:
            try:
                verification = reglage.dechiffrer(brut) == reglage.attendu(texte)
            except ValueError:
                verification = False
        affiche = coder(brut, format_sortie) if reglage.binaire else brut
        return {"entree": texte, "brut": brut, "affiche": affiche, "verification": verification}
    if reglage.dechiffrer is None:
        raise ValueError("Collez la clé privée pour déchiffrer.")
    entree = decoder(texte, format_sortie) if reglage.binaire else texte
    clair = reglage.dechiffrer(entree)
    return {"entree": entree, "brut": clair, "affiche": clair, "verification": None}


def attaquer_cesar(texte: str) -> None:
    with st.expander("Retrouver la clé sans la connaître"):
        comptes = t.frequences(texte)
        if not comptes:
            st.caption("Saisissez un texte chiffré pour lancer l'attaque.")
            return
        lettre, nombre = comptes[0]
        k = (t.ALPHABET.index(lettre) - t.ALPHABET.index("E")) % 26
        st.write(f"**Analyse fréquentielle.** {lettre} est la lettre la plus fréquente ({nombre} fois). "
                 f"Si elle remplace E, la clé est **k = {k}**. Sur un texte court, cette hypothèse est peu fiable.")
        st.write("**Force brute.** Les 26 clés possibles :")
        tableau([{"k": i, "Texte obtenu": t.dechiffrer_cesar(texte[:120], i)} for i in range(26)])


def reprendre(texte: str, sens: str) -> None:
    st.session_state.texte_saisi = texte
    st.session_state.sens = sens


def main() -> None:
    ui.header("Chiffrement de texte", "Les méthodes du cours, de César à RSA")
    erreur = reglage = None
    with st.sidebar:
        ui.brand("Méthode")
        methode = st.selectbox("Méthode", list(FICHES), format_func=lambda m: f"{m} · {FICHES[m][0].lower()}",
                               label_visibility="collapsed")
        st.divider()
        ui.etiquette("02", "Clé")
        try:
            reglage = REGLAGES[methode]()
        except ValueError as err:
            erreur = str(err)
        st.caption("Usage pédagogique · N'utilisez pas de texte confidentiel.")

    statut, pages, formule, resume = FICHES[methode]
    with st.container(border=True):
        st.markdown(f"**{methode}** · {statut} · cours, pages {pages}")
        st.latex(formule)
        st.caption(resume)

    gauche, droite = st.columns(2)
    with gauche:
        sens = st.segmented_control("Opération", ["Chiffrer", "Déchiffrer"], default="Chiffrer", key="sens", required=True)
        chiffrement = sens == "Chiffrer"
        texte = st.text_area("Texte clair" if chiffrement else "Texte chiffré", key="texte_saisi", height=190, max_chars=200_000,
                             placeholder="Saisissez votre texte ici")
        format_sortie = "Base64"
        if reglage and reglage.binaire:
            format_sortie = st.radio("Format du texte chiffré", ["Base64", "Hexadécimal"], horizontal=True)
        bouton, exemple = st.columns(2)
        lancer = bouton.button(sens, type="primary", width="stretch", disabled=reglage is None)
        exemple.button("Exemple", width="stretch", on_click=reprendre,
                       args=(EXEMPLES.get(methode, "Cryptographie à l'ENS de Meknès"), "Chiffrer"))

    # Un résultat n'est affiché que s'il correspond encore à ce qui est à l'écran.
    demande = (methode, reglage.parametres, texte, sens, format_sortie) if reglage else None
    if lancer:
        st.session_state.pop("resultat_texte", None)
        if not texte.strip():
            erreur = "Saisissez un texte."
        else:
            try:
                st.session_state.resultat_texte = {"demande": demande, **executer(reglage, texte, chiffrement, format_sortie)}
            except ValueError as err:
                erreur = str(err)
    resultat = st.session_state.get("resultat_texte")

    with droite:
        if erreur:
            st.error(erreur)
        elif resultat is None or resultat["demande"] != demande:
            st.info(f"Cliquez sur « {sens} » pour afficher le résultat.")
        else:
            st.markdown("Texte chiffré" if chiffrement else "Texte déchiffré")
            st.code(resultat["affiche"], language=None, wrap_lines=True, height=190)
            if resultat["verification"]:
                st.success("Vérifié : le déchiffrement redonne le texte de départ"
                           + ("." if reglage.binaire else ", sans accents ni minuscules."
                              if methode not in ("Hill", "RSA") else ", réduit à ses lettres."))
            elif resultat["verification"] is False:
                st.error("La clé privée ne correspond pas à la clé publique : ce texte ne pourra pas être déchiffré avec elle.")
            a, b = st.columns(2)
            a.download_button("Télécharger", resultat["affiche"], "texte_chiffre.txt" if chiffrement else "texte_clair.txt",
                              width="stretch")
            if chiffrement:
                b.button("Déchiffrer ce résultat", width="stretch", on_click=reprendre, args=(resultat["affiche"], "Déchiffrer"))

    if methode == "César" and not chiffrement:
        attaquer_cesar(texte)
    if reglage and reglage.etapes and not erreur and resultat and resultat["demande"] == demande:
        with st.expander("Voir les calculs", expanded=True):
            reglage.etapes(resultat["entree"], resultat["brut"])


main()
