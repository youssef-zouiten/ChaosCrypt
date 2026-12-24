"""Méthodes de chiffrement de texte du cours « Cryptographie et sécurité informatique » (Pr. EL KADDOUHI).

Les noms de fonctions suivent ceux du cahier des charges du notebook. Les méthodes classiques,
Feistel et RSA par blocs sont écrites à la main ; DES, 3DES, AES et RSA-OAEP utilisent PyCryptodome.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter

from Crypto.Cipher import AES, DES, DES3, PKCS1_OAEP
from Crypto.Hash import SHA256
from Crypto.PublicKey import RSA
from Crypto.Random import get_random_bytes
from Crypto.Util.Padding import pad, unpad

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# --- Arithmétique modulaire (cours, pages 11 à 22) ---


def pgcd(a: int, b: int) -> int:
    """Algorithme d'Euclide : pgcd(a, b) = pgcd(b, a mod b)."""
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def euclide_etendu(a: int, b: int) -> tuple[int, int, int]:
    """Renvoie (d, u, v) tels que a·u + b·v = d = pgcd(a, b)."""
    u, v, u1, v1 = 1, 0, 0, 1
    while b:
        q, r = divmod(a, b)
        a, b = b, r
        u, u1 = u1, u - q * u1
        v, v1 = v1, v - q * v1
    return a, u, v


def inverse_modulaire(a: int, n: int) -> int:
    d, u, _ = euclide_etendu(a % n, n)
    if d != 1:
        raise ValueError(f"{a} n'a pas d'inverse modulo {n}, car pgcd({a}, {n}) = {d}.")
    return u % n


def est_premier(n: int) -> bool:
    """Teste les diviseurs jusqu'à √n."""
    return n >= 2 and all(n % d for d in range(2, math.isqrt(n) + 1))


def determinant(matrice: list[list[int]]) -> int:
    if len(matrice) == 1:
        return matrice[0][0]
    return sum((-1) ** j * matrice[0][j] * determinant(_mineur(matrice, 0, j)) for j in range(len(matrice)))


def _mineur(matrice: list[list[int]], ligne: int, colonne: int) -> list[list[int]]:
    return [l[:colonne] + l[colonne + 1 :] for i, l in enumerate(matrice) if i != ligne]


def inverse_matrice_modulaire(matrice: list[list[int]], n: int) -> list[list[int]]:
    """K⁻¹ = det(K)⁻¹ × transposée de la comatrice, modulo n."""
    det = determinant(matrice) % n
    if pgcd(det, n) != 1:
        raise ValueError(f"Matrice non inversible modulo {n} : son déterminant vaut {det} et pgcd({det}, {n}) ≠ 1.")
    inv_det = inverse_modulaire(det, n)
    taille = range(len(matrice))
    return [[inv_det * (-1) ** (i + j) * determinant(_mineur(matrice, j, i)) % n for j in taille] for i in taille]


# --- Préparation du texte ---


def normaliser(texte: str) -> str:
    """Majuscules sans accents. Espaces, chiffres et ponctuation sont conservés."""
    texte = texte.upper().replace("Œ", "OE").replace("Æ", "AE")
    return "".join(c for c in unicodedata.normalize("NFD", texte) if not unicodedata.combining(c))


def lettres_seules(texte: str) -> str:
    """Texte normalisé réduit aux lettres A à Z."""
    return "".join(c for c in normaliser(texte) if c in ALPHABET)


def _cle_lettres(cle: str) -> str:
    lettres = lettres_seules(cle)
    if not lettres:
        raise ValueError("La clé doit contenir au moins une lettre.")
    return lettres


def _substituer(texte: str, transformation) -> str:
    """Applique transformation(valeur de la lettre, rang de la lettre) et laisse les autres caractères."""
    resultat, rang = [], 0
    for c in normaliser(texte):
        if c in ALPHABET:
            c = ALPHABET[transformation(ALPHABET.index(c), rang) % 26]
            rang += 1
        resultat.append(c)
    return "".join(resultat)


# --- Cryptographie classique (cours, pages 28 à 44) ---


def _blocs(texte: str, taille: int) -> list[str]:
    return [texte[i : i + taille] for i in range(0, len(texte), taille)]


def _completer(texte: str, taille: int) -> str:
    return texte + "X" * (-len(texte) % taille)


def _verifier_longueur(texte: str, taille: int) -> None:
    if len(texte) % taille:
        raise ValueError(f"Le texte chiffré compte {len(texte)} lettres : il en faut un multiple de {taille}.")


def chiffrer_cesar(texte: str, cle: int) -> str:
    return _substituer(texte, lambda p, _: p + cle)


def dechiffrer_cesar(texte_chiffre: str, cle: int) -> str:
    return _substituer(texte_chiffre, lambda c, _: c - cle)


def frequences(texte: str) -> list[tuple[str, int]]:
    """Lettres présentes, de la plus fréquente à la moins fréquente."""
    return Counter(lettres_seules(texte)).most_common()


def _verifier_affine(a: int) -> None:
    if pgcd(a, 26) != 1:
        raise ValueError(f"a = {a} est refusé : pgcd({a}, 26) = {pgcd(a, 26)}, il doit valoir 1.")


def chiffrer_affine(texte: str, a: int, b: int) -> str:
    _verifier_affine(a)
    return _substituer(texte, lambda p, _: a * p + b)


def dechiffrer_affine(texte_chiffre: str, a: int, b: int) -> str:
    _verifier_affine(a)
    inverse = inverse_modulaire(a, 26)
    return _substituer(texte_chiffre, lambda c, _: inverse * (c - b))


def chiffrer_vigenere(texte: str, cle: str) -> str:
    """La clé n'avance que sur les lettres : espaces et ponctuation ne la consomment pas."""
    k = [ALPHABET.index(c) for c in _cle_lettres(cle)]
    return _substituer(texte, lambda p, i: p + k[i % len(k)])


def dechiffrer_vigenere(texte_chiffre: str, cle: str) -> str:
    k = [ALPHABET.index(c) for c in _cle_lettres(cle)]
    return _substituer(texte_chiffre, lambda c, i: c - k[i % len(k)])


def _multiplier_blocs(texte: str, matrice: list[list[int]]) -> str:
    """Multiplie chaque bloc, écrit en colonne, par la matrice modulo 26."""
    resultat = []
    for bloc in _blocs(texte, len(matrice)):
        vecteur = [ALPHABET.index(c) for c in bloc]
        resultat += [ALPHABET[sum(k * p for k, p in zip(ligne, vecteur)) % 26] for ligne in matrice]
    return "".join(resultat)


def chiffrer_hill(texte: str, matrice_cle: list[list[int]]) -> str:
    """C = K·P mod 26. Le dernier bloc est complété par des X."""
    inverse_matrice_modulaire(matrice_cle, 26)  # refuse une clé qui empêcherait le déchiffrement
    return _multiplier_blocs(_completer(lettres_seules(texte), len(matrice_cle)), matrice_cle)


def dechiffrer_hill(texte_chiffre: str, matrice_cle: list[list[int]]) -> str:
    inverse = inverse_matrice_modulaire(matrice_cle, 26)
    texte = lettres_seules(texte_chiffre)
    _verifier_longueur(texte, len(matrice_cle))
    return _multiplier_blocs(texte, inverse)


# --- Cryptographie symétrique moderne (cours, pages 46 à 104) ---


def decoder_utf8(donnees: bytes) -> str:
    try:
        return donnees.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Déchiffrement impossible : la clé ou le texte chiffré est incorrect.") from exc


def _retirer_padding(donnees: bytes, taille: int) -> bytes:
    try:
        return unpad(donnees, taille)
    except ValueError as exc:
        raise ValueError("Déchiffrement impossible : la clé ou le texte chiffré est incorrect.") from exc


# Feistel réduit pour suivre chaque tour à la main : blocs de 16 bits, moitiés de 8 bits, 4 tours.
# Mêmes choix que le notebook Cryptographie_Chiffrement_Dechiffrement.ipynb.
NB_TOURS_FEISTEL = 4


def sous_cles_feistel(cle: str) -> list[int]:
    """kᵢ = (i-ème octet de la clé + i) mod 256. Une clé courte est répétée."""
    octets = cle.encode("utf-8")
    if not octets:
        raise ValueError("La clé ne peut pas être vide.")
    return [(octets[(i - 1) % len(octets)] + i) % 256 for i in range(1, NB_TOURS_FEISTEL + 1)]


def fonction_F(bloc: int, sous_cle: int) -> int:
    """F(R, k) = (R ⊕ k) ⋘ 3 sur 8 bits. Fonction simplifiée pour apprendre : elle n'est pas sûre."""
    x = bloc ^ sous_cle
    return ((x << 3) | (x >> 5)) & 0xFF


def tours_feistel(bloc: bytes, sous_cles: list[int]) -> list[tuple[int, int]]:
    """Valeurs (Lᵢ, Rᵢ) de (L₀, R₀) à (Lₜ, Rₜ)."""
    gauche, droite = bloc
    etapes = [(gauche, droite)]
    for k in sous_cles:
        gauche, droite = droite, gauche ^ fonction_F(droite, k)
        etapes.append((gauche, droite))
    return etapes


def tours_inverses_feistel(bloc: bytes, sous_cles: list[int]) -> list[tuple[int, int]]:
    """Valeurs de (Lₜ, Rₜ) à (L₀, R₀), avec les sous-clés prises dans l'ordre inverse."""
    gauche, droite = bloc
    etapes = [(gauche, droite)]
    for k in reversed(sous_cles):
        gauche, droite = droite ^ fonction_F(gauche, k), gauche
        etapes.append((gauche, droite))
    return etapes


def _feistel(donnees: bytes, tours, sous_cles: list[int]) -> bytes:
    return b"".join(bytes(tours(donnees[i : i + 2], sous_cles)[-1]) for i in range(0, len(donnees), 2))


def chiffrer_feistel(texte: str, cle: str) -> bytes:
    return _feistel(pad(texte.encode("utf-8"), 2), tours_feistel, sous_cles_feistel(cle))


def dechiffrer_feistel(texte_chiffre: bytes, cle: str) -> str:
    sous_cles = sous_cles_feistel(cle)
    _verifier_blocs(texte_chiffre, 2)
    return decoder_utf8(_retirer_padding(_feistel(texte_chiffre, tours_inverses_feistel, sous_cles), 2))


def _verifier_blocs(donnees: bytes, taille: int) -> None:
    if not donnees or len(donnees) % taille:
        raise ValueError(f"Le texte chiffré compte {len(donnees)} octets : il en faut un multiple non nul de {taille}.")


TAILLES_CLE = {"DES": (8,), "3DES": (16, 24), "AES": (16, 24, 32)}
_MODULES = {"DES": DES, "3DES": DES3, "AES": AES}


def _verifier_cle(algorithme: str, cle: bytes) -> bytes:
    tailles = TAILLES_CLE[algorithme]
    if len(cle) not in tailles:
        attendu = ", ".join(map(str, tailles[:-1])) + (" ou " if len(tailles) > 1 else "") + str(tailles[-1])
        raise ValueError(f"La clé {algorithme} fait {len(cle)} octets : il en faut {attendu}.")
    if algorithme == "3DES":
        try:
            DES3.adjust_key_parity(cle)
        except ValueError as exc:
            raise ValueError("Clé 3DES refusée : ses parties sont identiques, ce qui revient à un simple DES.") from exc
    return cle


def _chiffrer_blocs(algorithme: str, texte: str, cle: bytes, mode: str) -> bytes:
    """En CBC, un IV aléatoire est placé devant le texte chiffré."""
    module, cle = _MODULES[algorithme], _verifier_cle(algorithme, cle)
    donnees = pad(texte.encode("utf-8"), module.block_size)
    if mode == "ECB":
        return module.new(cle, module.MODE_ECB).encrypt(donnees)
    iv = get_random_bytes(module.block_size)
    return iv + module.new(cle, module.MODE_CBC, iv=iv).encrypt(donnees)


def _dechiffrer_blocs(algorithme: str, donnees: bytes, cle: bytes, mode: str) -> str:
    module, cle = _MODULES[algorithme], _verifier_cle(algorithme, cle)
    taille = module.block_size
    _verifier_blocs(donnees, taille)
    if mode == "ECB":
        clair = module.new(cle, module.MODE_ECB).decrypt(donnees)
    else:
        if len(donnees) < 2 * taille:
            raise ValueError("Le texte chiffré en CBC doit contenir l'IV suivi d'au moins un bloc.")
        clair = module.new(cle, module.MODE_CBC, iv=donnees[:taille]).decrypt(donnees[taille:])
    return decoder_utf8(_retirer_padding(clair, taille))


def chiffrer_des(texte: str, cle: bytes, mode: str = "CBC") -> bytes:
    return _chiffrer_blocs("DES", texte, cle, mode)


def dechiffrer_des(texte_chiffre: bytes, cle: bytes, mode: str = "CBC") -> str:
    return _dechiffrer_blocs("DES", texte_chiffre, cle, mode)


def chiffrer_3des(texte: str, cle: bytes, mode: str = "CBC") -> bytes:
    return _chiffrer_blocs("3DES", texte, cle, mode)


def dechiffrer_3des(texte_chiffre: bytes, cle: bytes, mode: str = "CBC") -> str:
    return _dechiffrer_blocs("3DES", texte_chiffre, cle, mode)


def chiffrer_aes(texte: str, cle: bytes, mode: str = "CBC") -> bytes:
    return _chiffrer_blocs("AES", texte, cle, mode)


def dechiffrer_aes(texte_chiffre: bytes, cle: bytes, mode: str = "CBC") -> str:
    return _dechiffrer_blocs("AES", texte_chiffre, cle, mode)


# --- RSA (cours, pages 108 à 118) ---


def generer_cles_rsa(p: int, q: int, e: int | None = None) -> dict[str, int]:
    """Calcule n, φ(n), e et d. Sans e imposé, prend le plus petit entier convenable."""
    for nom, valeur in (("p", p), ("q", q)):
        if not est_premier(valeur):
            raise ValueError(f"{nom} = {valeur} n'est pas premier.")
    if p == q:
        raise ValueError("p et q doivent être distincts.")
    n, phi = p * q, (p - 1) * (q - 1)
    if n <= 26:
        raise ValueError(f"n = {n} est trop petit : il doit dépasser 26 pour coder toutes les lettres.")
    if e is None:
        e = next(x for x in range(2, phi) if pgcd(x, phi) == 1)
    if not 1 < e < phi or pgcd(e, phi) != 1:
        raise ValueError(f"e = {e} est refusé : il faut 1 < e < {phi} et pgcd(e, {phi}) = 1.")
    return {"n": n, "phi": phi, "e": e, "d": inverse_modulaire(e, phi)}


def chiffrer_rsa(texte: str, cle_publique: tuple[int, int]) -> str:
    """Code A=01 … Z=26 comme le cours, puis C = Mᵉ mod n pour chaque lettre."""
    e, n = cle_publique
    largeur = max(2, len(str(n - 1)))
    return " ".join(str(pow(ALPHABET.index(c) + 1, e, n)).zfill(largeur) for c in lettres_seules(texte))


def dechiffrer_rsa(texte_chiffre: str, cle_privee: tuple[int, int]) -> str:
    d, n = cle_privee
    lettres = []
    for bloc in texte_chiffre.split():
        if not (bloc.isascii() and bloc.isdigit()) or int(bloc) >= n:
            raise ValueError(f"Bloc « {bloc[:20]} » invalide : il faut des nombres inférieurs à n = {n}, séparés par des espaces.")
        m = pow(int(bloc), d, n)
        if not 1 <= m <= 26:
            raise ValueError("Déchiffrement impossible : la clé ou le texte chiffré est incorrect.")
        lettres.append(ALPHABET[m - 1])
    return "".join(lettres)


def generer_cles_rsa_oaep(bits: int = 2048) -> tuple[str, str]:
    """Renvoie (clé publique, clé privée) au format PEM."""
    cle = RSA.generate(bits)
    return cle.public_key().export_key().decode(), cle.export_key().decode()


def _lire_pem(pem: str) -> RSA.RsaKey:
    try:
        return RSA.import_key(pem.strip())
    except (ValueError, IndexError, TypeError) as exc:
        raise ValueError("Clé RSA illisible : collez la clé PEM entière, lignes BEGIN et END comprises.") from exc


def chiffrer_rsa_oaep(texte: str, cle_publique: str) -> bytes:
    cle = _lire_pem(cle_publique)
    taille = cle.size_in_bytes() - 2 * SHA256.digest_size - 2
    if taille < 1:
        raise ValueError("Clé RSA trop courte pour OAEP avec SHA-256.")
    donnees = texte.encode("utf-8")
    rsa = PKCS1_OAEP.new(cle, hashAlgo=SHA256)
    return b"".join(rsa.encrypt(donnees[i : i + taille]) for i in range(0, max(len(donnees), 1), taille))


def dechiffrer_rsa_oaep(texte_chiffre: bytes, cle_privee: str) -> str:
    cle = _lire_pem(cle_privee)
    if not cle.has_private():
        raise ValueError("Le déchiffrement demande la clé privée, pas la clé publique.")
    taille = cle.size_in_bytes()
    _verifier_blocs(texte_chiffre, taille)
    rsa = PKCS1_OAEP.new(cle, hashAlgo=SHA256)
    try:
        clair = b"".join(rsa.decrypt(texte_chiffre[i : i + taille]) for i in range(0, len(texte_chiffre), taille))
    except ValueError as exc:
        raise ValueError("Déchiffrement impossible : la clé ou le texte chiffré est incorrect.") from exc
    return decoder_utf8(clair)
