# Projet 8 — Chiffrement d'Images RGB par Cartes Chaotiques (Déploiement Streamlit)

Application web interactive déployant l'algorithme complet du notebook **`Projet8 (10).ipynb`** :

- **Trois cartes chaotiques** : Logistic Map, Skew Tent Map ($q = 0.49$) et PWLCM.
- **Permutations bijectives** (`P1`, `P2`) et **matrices S-Box dynamiques** (`SB1`, `SB2`, $256 \times 256$).
- **Chiffrement & Déchiffrement RGB** : pré-diffusion XOR, calcul d'`IV`, diffusion chaînée et substitution dynamique sélectionnée par le vecteur de contrôle `C`.
- **Déchiffrement autonome** via export/import **PNG sans perte** et gestion de clé JSON.
- **Analyses statistiques & cryptographiques** : entropie de Shannon, test du Khi-deux, histogrammes RGB, corrélations H/V/D (3000 paires), analyse différentielle NPCR/UACI, sensibilité aux paramètres ($\delta = 10^{-14}$), espace des clés nominal ($> 2^{100}$) et benchmark multi-images exportable en CSV/JSON.

---

## Structure du projet

```text
projet8-crypto-deploy/
├── app.py                   # Interface web Streamlit (5 onglets)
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
│   ├── metrics.py           # Entropie, corrélations, NPCR/UACI, sensibilité, keyspace
│   └── samples.py           # Images de test synthétiques et encodage PNG sans perte
└── tests/
    └── test_crypto.py       # Tests unitaires (réversibilité, bijectivité, métriques)
```

---

## 1. Exécution en local (Windows / Linux / macOS)

### Prérequis
- **Python 3.10+** (sur Windows, installer depuis [python.org](https://www.python.org/downloads/) ou via `winget install Python.Python.3.11`).

### Lancement
```bash
# 1. Créer et activer un environnement virtuel
python -m venv .venv
# Windows PowerShell :
.venv\Scripts\Activate.ps1
# Linux / macOS :
# source .venv/bin/activate

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer les tests unitaires
python -m unittest discover -s tests -v

# 4. Démarrer l'application Streamlit
streamlit run app.py
```

L'application sera accessible sur `http://localhost:8501`.

---

## 2. Déploiement gratuit sur Streamlit Community Cloud (recommandé)

1. Créez un dépôt GitHub et poussez le contenu de ce dossier (`projet8-crypto-deploy`) à la racine du dépôt :
   ```bash
   git init
   git add .
   git commit -m "Initial commit - Projet 8 Streamlit deployment"
   git branch -M main
   git remote add origin https://github.com/<votre-utilisateur>/<votre-repo>.git
   git push -u origin main
   ```
2. Rendez-vous sur [share.streamlit.io](https://share.streamlit.io/) et connectez votre compte GitHub.
3. Cliquez sur **New app**, sélectionnez votre dépôt, la branche `main` et le fichier principal **`app.py`**.
4. Cliquez sur **Deploy** : Streamlit installe `requirements.txt` et publie l'URL publique.

---

## 3. Déploiement sur Hugging Face Spaces (Streamlit ou Docker)

### Option A — Space Streamlit natif
1. Créez un nouveau Space sur [huggingface.co/spaces](https://huggingface.co/spaces) avec le SDK **Streamlit**.
2. Poussez tous les fichiers (`app.py`, `src/`, `requirements.txt`, `.streamlit/`).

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
