# PixelLab — Projet 8

La page d'accueil mène à deux espaces séparés :

- **Image** (`/image`) : chiffrement d'images RGB par cartes chaotiques.
- **Texte** (`/texte`) : César, affine, Vigenère, Hill, Feistel, DES, 3DES, AES et RSA, d'après le cours du Pr. EL KADDOUHI.

L’interface regroupe les paramètres par carte et affiche les résultats de l’onglet sélectionné. Cette version a été testée sous Python 3.11 et 3.12 avec Streamlit 1.69. Les téléchargements PNG des onglets Chiffrer et Déchiffrer ont été vérifiés avec la mire chromatique.

Dans CMD, à la racine du projet, exécuter les deux commandes suivantes.

```cmd
python -m pip install -r requirements.txt
python -m streamlit run app.py
```


Application web interactive déployant l'algorithme complet du notebook **`Projet8_corrige.ipynb`** :

- **Trois cartes chaotiques** : Logistic Map, Skew Tent Map ($q = 0.49$) et PWLCM.
- **Permutations bijectives** (`P1`, `P2`) et **matrices S-Box dynamiques** (`SB1`, `SB2`, $256 \times 256$).
- **Chiffrement & Déchiffrement RGB** : pré-diffusion XOR, calcul d'`IV`, diffusion chaînée et substitution dynamique sélectionnée par le vecteur de contrôle `C`.
- **Déchiffrement autonome** via export/import **PNG sans perte** et gestion de clé JSON.
- **Analyses statistiques & cryptographiques** : entropie de Shannon, test du Khi-deux, histogrammes RGB, corrélations H/V/D (3000 paires), analyse différentielle NPCR/UACI, sensibilité aux paramètres ($\delta = 10^{-14}$), espace des clés nominal ($> 2^{100}$) et benchmark multi-images exportable en CSV/JSON.

---

## Espace Texte

- **César, affine, Vigenère** : le texte passe en majuscules sans accents. Les espaces, chiffres et signes sont conservés et ne consomment pas la clé.
- **Hill et RSA du cours** : seules les lettres A à Z sont chiffrées. Hill complète le dernier bloc par des X.
- **Feistel, DES, 3DES, AES, RSA-OAEP** : tout texte UTF-8, avec un résultat en Base64 ou en hexadécimal. En CBC, l'IV est placé au début du résultat.
- La fonction F et les sous-clés de Feistel sont simplifiées pour l'apprentissage, avec les mêmes choix que le notebook de cryptographie. DES, 3DES, AES et RSA-OAEP utilisent PyCryptodome.
- Page 38 du cours, « SALUT » avec la clé « CLEF » donne ULPZV, et non ULPAV : U (20) + F (5) = 25, soit Z.

## Vérification locale

Le fichier `verification.txt` consigne les tests exécutés. Pour les reproduire depuis la racine du dossier après installation :

```bash
python -m unittest discover -s tests -v
```

Les tests comparent le chiffré, octet par octet, à une transcription directe des boucles du notebook. La construction Docker et la publication distante restent à vérifier.

### Images acceptées

- **Formats** : PNG, JPEG (photos de téléphone comprises), WebP, BMP, GIF (première image), TIFF, AVIF et HEIC. Toute image est convertie en RGB 8 bits, et la rotation EXIF des photos est appliquée.
- **Taille minimale** : 86 pixels, imposée par l'algorithme (3 × N × M ≥ 256).
- **Grandes images** : jusqu'à 8,3 millions de pixels (4K), l'image est chiffrée telle quelle. Au-delà, elle est réduite avant chiffrement et le site l'indique. Le déchiffrement restitue alors exactement la version réduite. Au-delà de 120 millions de pixels, le fichier est refusé.
- **Poids** : 100 Mo par fichier (`maxUploadSize` dans `.streamlit/config.toml`), 4 Kio par clé JSON.

La variable d'environnement `PIXELLAB_MAX_PIXELS` règle le seuil de réduction selon la mémoire du serveur. Pics mesurés pour une session, tous onglets ouverts : environ 0,7 Go à 2 000 000, 0,95 Go à 8 300 000 (valeur par défaut) et 1,2 Go à 12 500 000 (photo de 12 Mpx non réduite). L'application seule occupe environ 0,35 Go. Le serveur garde au plus deux résultats d'image à la fois : avec cinq visiteurs ayant chacun chiffré une image de 8,25 millions de pixels, il occupe environ 1,1 Go, contre 1,9 Go sans cette limite.

Utiliser des images non sensibles. Conserver le fichier JSON séparément du PNG chiffré. Le JSON contient les six paramètres en clair.

Pour une démonstration, choisir une mire, télécharger la clé JSON et le PNG chiffré, puis ouvrir une nouvelle session. Importer la clé dans la barre latérale et charger le PNG dans l’onglet de déchiffrement indépendant.

## Structure du projet

```text
ChaosCrypt/
├── app.py                   # Point d'entrée : navigation entre les pages
├── vues/
│   ├── accueil.py           # Choix entre Image et Texte
│   ├── image.py             # Espace Image (6 onglets)
│   └── texte.py             # Espace Texte (9 méthodes)
├── requirements.txt         # Dépendances Python
├── Dockerfile               # Image Docker prête pour le cloud
├── .dockerignore
├── .gitignore
├── .streamlit/
│   └── config.toml          # Configuration serveur et thème
├── src/
│   ├── __init__.py
│   ├── chaos.py             # Cartes chaotiques, AL/BL/CL, C, P1/P2, S-Box, Khi-deux
│   ├── cipher.py            # IV, chiffrement et déchiffrement RGB exact
│   ├── imports.py           # Lecture et contrôle de la clé JSON
│   ├── interface.py         # Thème et composants visuels
│   ├── metrics.py           # Entropie, corrélations, NPCR/UACI, sensibilité, keyspace
│   ├── texte.py             # Méthodes de chiffrement de texte
│   └── samples.py           # Import de toute image, mires et encodage PNG sans perte
└── tests/
    ├── test_crypto.py       # Réversibilité, bijectivité, métriques
    ├── test_entrees.py      # Clé JSON et fichiers invalides
    ├── test_metriques.py    # NPCR, UACI et MSE comparés aux formules directes
    ├── test_toute_image.py  # Formats, tailles et conformité au notebook
    ├── test_texte.py        # Exemples du cours, vecteurs de référence, réversibilité
    └── test_pages.py        # Parcours des pages
```

---

## 1. Exécution en local (Windows / Linux / macOS)

### Prérequis
- **Python 3.11+** (sur Windows, installer depuis [python.org](https://www.python.org/downloads/) ou via `winget install Python.Python.3.11`).

### Lancement
```bash
# 1. Créer et activer un environnement virtuel
python -m venv .venv
# Windows PowerShell :
.venv\Scripts\Activate.ps1
# Linux / macOS :
# source .venv/bin/activate

# 2. Installer les dépendances
python -m pip install -r requirements.txt

# 3. Lancer les tests unitaires
python -m unittest discover -s tests -v

# 4. Démarrer l'application Streamlit
python -m streamlit run app.py
```

L'application sera accessible sur `http://localhost:8501`.

---

## 2. Déploiement gratuit sur Streamlit Community Cloud (recommandé)

1. Rendez-vous sur [share.streamlit.io](https://share.streamlit.io/) et connectez-vous avec GitHub.
2. Si l'application existe déjà, elle se met à jour à chaque modification de sa branche (`main`) et réinstalle `requirements.txt` si besoin. En cas de blocage, choisissez **Reboot** dans le menu de l'application.
3. Sinon, cliquez sur **Create app**, puis indiquez le dépôt `youssef-zouiten/ChaosCrypt`, la branche `main` et le fichier principal `app.py`, et cliquez sur **Deploy**.
4. Si l'application dépasse la mémoire disponible, ajoutez `PIXELLAB_MAX_PIXELS = "2000000"` dans **Settings > Secrets**, puis redémarrez-la.

---

## 3. Déploiement sur Hugging Face Spaces (Streamlit ou Docker)

### Option A — Space Streamlit natif
1. Créez un nouveau Space sur [huggingface.co/spaces](https://huggingface.co/spaces) avec le SDK **Streamlit**.
2. Poussez tous les fichiers (`app.py`, `vues/`, `src/`, `requirements.txt`, `.streamlit/`).

### Option B — Space Docker (ou Render / Railway / Cloud Run)
Le `Dockerfile` fourni écoute automatiquement sur `${PORT:-8501}` :
- Pour **Hugging Face Spaces (Docker)** : définissez `app_port: 8501` dans les métadonnées du Space (ou `ENV PORT=7860`).
- En local avec Docker :
  ```bash
  docker build -t projet8-crypto .
  docker run -p 8501:8501 projet8-crypto
  ```

---

## Remarque importante sur la sécurité et les formats d'image

- **Format PNG obligatoire pour les images chiffrées** : téléchargez toujours l'image chiffrée au format **PNG** (sans perte). La conversion en JPEG détruit la précision des octets et rend le déchiffrement exact impossible.
- **Portée académique** : comme documenté dans le notebook (Partie 10), cet algorithme est une construction expérimentale et pédagogique utilisant la précision `float64` ; il ne doit pas être utilisé pour protéger des données sensibles en production.
