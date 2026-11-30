# Assistant RAG Basket — P10 DSML

Application de recherche et de question-réponse sur un corpus de documents autour du basket/NBA. Le projet combine recherche vectorielle locale avec FAISS, génération et embeddings Gemini, réponses structurées validées avec Pydantic, instrumentation Logfire facultative et évaluation RAGAS.

> **État des fichiers disponibles :** les fichiers source fournis dans le snapshot sont à plat, alors que leurs imports et le `Makefile` décrivent une organisation en packages `src.*`. Les commandes ci-dessous correspondent à l’organisation attendue du dépôt. Vérifiez que les fichiers sont replacés dans ces packages avant de les lancer. L’interface `GeminiChat.py` est présente à la racine du snapshot; la cible `make app` du Makefile pointe encore vers `app/GeminiChat.py` et doit être corrigée si ce fichier n’existe pas.

## Architecture

```text
Documents (data/raw)
        │
        ▼
Chargeur et découpage (src.ingestion)
        │  documents.json / chunks
        ▼
Indexeur ── embeddings locaux (ou Gemini en compatibilité) ──► FAISS + métadonnées (vector_db/)
                                      ▲
                                      │ recherche sémantique
Streamlit (GeminiChat.py) ──► Retriever / VectorStoreManager
                                      │ contexte récupéré
                                      ▼
                         Gemini via Pydantic AI
                           réponse RAGAnswer validée
                                      │
               ┌──────────────────────┴─────────────────────┐
               ▼                                            ▼
       Logfire (traces)                            RAGAS (évaluation)
```

Les traces ne doivent contenir ni prompts ni clés API : le code d’observabilité utilise des attributs de modèle, longueur de prompt, nombres d’éléments, catégories et identifiants de question. Logfire est facultatif si aucun jeton n’est configuré. Le script d’évaluation distingue `structured` (sortie Pydantic AI) et `fallback` (repli direct de l’évaluateur vers Gemini). **À noter :** la version actuelle de `src/llm/structured_rag.py` replie elle-même sur Gemini si son agent structuré échoue, mais renvoie seulement un `RAGAnswer`; ce cas interne n’est donc pas distinguable de `structured` par l’évaluateur tant que cette fonction ne retourne pas le mode (correctif proposé dans `evaluate_ragas.patch`; appliquer ce patch depuis la racine du dépôt après vérification).

## Prérequis

- Python **3.10 ou ultérieur** (`pyproject.toml` déclare `>=3.10`).
- Une clé Google Gemini : `GOOGLE_API_KEY` ou `GEMINI_API_KEY`.
- GNU Make seulement pour les commandes `make` (sur Windows, installer GNU Make, par exemple via Chocolatey ou Git Bash).
- Le corpus source à indexer dans `data/raw/` et, pour l’évaluation métier, `data/evaluation/questions_metier.csv`.
- Les bibliothèques système nécessaires à PyMuPDF et, pour l’OCR de PDF image, Tesseract installé séparément. L’OCR dépend de `pytesseract` et Pillow.

FAISS/NumPy et les bibliothèques natives peuvent demander une version Python disposant de roues compatibles avec le système. Si l’installation échoue sur Windows, utiliser un environnement Linux/WSL ou une version Python supportée par les roues des dépendances.

## Installation

### Linux / macOS

```bash
git clone <URL_DU_DEPOT>
cd P10_DSML
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Si requirements.txt a été généré (voir « Dépendances ») :
python -m pip install -r requirements.txt
# Ou directement depuis la déclaration du projet, avec outils de développement :
python -m pip install -e ".[dev]"
cp .env.example .env
```

### Windows PowerShell

```powershell
git clone <URL_DU_DEPOT>
cd P10_DSML
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Si requirements.txt est présent :
python -m pip install -r requirements.txt
# Ou depuis pyproject.toml, avec outils de développement :
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Si PowerShell bloque l’activation du venv, utilisez `Set-ExecutionPolicy -Scope Process Bypass` dans la session courante, ou lancez directement `.venv\Scripts\python.exe -m pip ...`.

### Avec uv

Depuis la racine du dépôt :

```bash
uv sync --extra dev
uv run python -m src.ingestion.data_loader
```

Pour la seule dépendance optionnelle base de données déclarée dans le projet : `uv sync --extra db` (ou `uv sync --extra dev --extra db`). Le code fourni ne requiert pas ce supplément pour le flux RAG principal.

## Configuration `.env`

Copier `.env.example` vers `.env` et y renseigner les valeurs localement. **Ne jamais committer `.env` ni publier ses valeurs.** Les noms observés dans l’exemple/configuration sont :

```dotenv
GOOGLE_API_KEY=
GEMINI_API_KEY=
GEMINI_MODEL=
GEMINI_EMBEDDING_MODEL=
DISABLE_SSL_VERIFY=0
LOGFIRE_TOKEN=
```

`GOOGLE_API_KEY` est prioritaire; `GEMINI_API_KEY` est accepté comme alias. `GEMINI_MODEL` et `GEMINI_EMBEDDING_MODEL` ont des valeurs par défaut définies dans `src/config.py`. `LOGFIRE_TOKEN` est facultatif. Garder `DISABLE_SSL_VERIFY=0` par défaut : ne l’activer que temporairement sur un réseau contrôlé, car cela désactive des vérifications TLS.

La dimension locale e5-base est 768. Pour Gemini, `GEMINI_EMBEDDING_DIM` vaut par défaut 768 (modèle d’embedding déclaré dans la configuration); vérifier la taille de sortie et régler cette variable à 3072 si le modèle renvoie cette dimension. Vérifier la dimension réellement retournée avant l’indexation. `CHUNK_SIZE` et `CHUNK_OVERLAP` sont configurables en caractères (approximations de tokens) dans `.env`; le défaut est 3000/300. Après toute modification de modèle ou de dimension, reconstruire l’index FAISS.

Le fichier `.env.example` fourni est incomplet comme modèle prêt à l’emploi (noms seuls, sans commentaires ni `LOGFIRE_TOKEN`); ne copiez aucune vraie clé dans la documentation ou les tickets.

## Embeddings locaux

Les embeddings sont locaux par défaut (`intfloat/multilingual-e5-base`, CPU), tandis que Gemini reste le LLM de génération et le juge RAGAS. Quand le dossier créé par `make model` est présent, il est détecté automatiquement; sinon le modèle est chargé depuis Hugging Face. Installer les dépendances via `python -m pip install -e .` (sentence-transformers installe PyTorch; choisir la roue CPU officielle PyTorch si l'installation standard tente CUDA).

Télécharger le modèle avec `make model`, ou définir `EMBEDDING_LOCAL_DIR=models/multilingual-e5-base` dans `.env`. Pour un poste hors ligne, copier ce dossier `models/multilingual-e5-base` (non versionné). Le code active `HF_HUB_OFFLINE=1` lorsque le chemin existe. Si le modèle n'est pas présent, le téléchargement initial nécessite un accès Hugging Face et peut dépendre du proxy/certificat d'entreprise.

Après tout changement de fournisseur ou de modèle, reconstruire l'index avec `python -m src.ingestion.indexer` : un index FAISS ne peut pas mélanger des espaces vectoriels. Le cache est dans `data/processed/embeddings_cache.json` et est invalidé par le modèle.

## Structure logique du projet

Les imports des sources et les commandes du Makefile présupposent cette organisation (certains dossiers ne figurent pas dans le snapshot transmis) :

```text
P10_DSML/
├── GeminiChat.py                 # interface Streamlit (à la racine dans le snapshot)
├── pyproject.toml
├── Makefile
├── .env.example
├── src/
│   ├── config.py
│   ├── models.py                 # Document, Chunk, RAGAnswer
│   ├── observability.py          # Logfire facultatif
│   ├── ssl_bypass.py
│   ├── ingestion/
│   │   ├── data_loader.py
│   │   └── indexer.py
│   ├── rag/
│   │   └── vector_store.py       # FAISS
│   ├── llm/
│   │   ├── embeddings.py       # dispatch embeddings local/Gemini
│   │   ├── gemini_client.py
│   │   └── structured_rag.py     # Pydantic AI + repli Gemini
│   └── evaluation/
│       └── evaluate_ragas.py
├── data/
│   ├── raw/                      # documents .txt, .pdf, .xlsx
│   ├── processed/                # documents.json produit par le chargeur
│   └── evaluation/
│       ├── questions_metier.csv
│       └── rapports et caches d’évaluation
├── vector_db/                    # index FAISS et métadonnées générés
├── reports/                      # exports de compatibilité
└── tests/
```

Le chargeur reconnaît les fichiers `.txt`, `.pdf` et `.xlsx` placés sous `data/raw/`; il écrit normalement `data/processed/documents.json`. L’index FAISS est créé à l’emplacement configuré dans `src/config.py` (`vector_db/faiss_index.bin` et `vector_db/metadata.json`). Les fichiers de données, index et caches sont générés localement et ne sont pas à considérer comme du code source.

## Utilisation

### 1. Charger les documents et construire l’index

```bash
python -m src.ingestion.data_loader
python -m src.ingestion.indexer
```

L’indexation utilise le modèle local par défaut. Le fournisseur Gemini optionnel peut prendre du temps selon les quotas. Elle crée/reconstruit le store FAISS.

Commandes `make` définies dans le Makefile fourni :

```bash
make help
make data         # data_loader puis indexer
make vectorstore  # indexer (reconstruit l’index à partir de documents.json)
```

`make data` construit déjà l’index; il n’est donc normalement pas nécessaire d’enchaîner ensuite `make vectorstore`, sauf pour le reconstruire.

### 2. Lancer l’application

Le fichier observé est à la racine :

```bash
streamlit run GeminiChat.py
```

Le Makefile contient actuellement `make app` qui cible `app/GeminiChat.py`; cette cible ne correspond pas au chemin du fichier disponible à la racine. Corriger la recette en `python -m streamlit run GeminiChat.py` si la disposition du dépôt est identique.

### 3. Évaluer avec RAGAS

Placer le jeu de questions dans `data/evaluation/questions_metier.csv`, puis lancer :

```bash
python -m src.evaluation.evaluate_ragas
python -m src.evaluation.evaluate_ragas --limit 5
python -m src.evaluation.evaluate_ragas --categories simple complexe --limit 10
# Ou, selon la recette Makefile :
make evaluate
```

Le jeu de questions transmis comprend **30 questions réparties en 4 catégories** : `simple`, `complexe`, `bruitée` et `hors-périmètre/numérique`. Le script vérifie les colonnes `question`, `ground_truth_expected` et `category`. `--limit N` limite le nombre de questions après le filtre de catégories.

L’évaluation génère les réponses du pipeline, puis appelle Gemini comme juge RAGAS : cela nécessite une clé valide, un accès réseau et du quota. Les réponses et métriques sont mises en cache localement; protéger les fichiers de données et ne pas y stocker de secrets.

Sorties définies par le script d’évaluation :

- `data/evaluation/ragas_detail_par_question.csv` : résultats détaillés par question, avec catégorie et mode `structured` / `fallback`.
- `data/evaluation/ragas_scores.csv` : scores détaillés fournis par RAGAS.
- `data/evaluation/ragas_scores_par_categorie.csv` et `.md` : moyennes de métriques par catégorie.
- `data/evaluation/ragas_scores_croises_categorie_metrique.csv` et `.md` : tableau croisé catégories × métriques.
- `data/evaluation/cache_reponses.json`, `data/evaluation/answers_cache.jsonl` : caches de réponses.
- `reports/ragas_input.csv`, `reports/ragas_scores.csv` : exports de compatibilité.

Les fichiers de rapports ne seront créés qu’après une évaluation réussie. Les erreurs d’API ou l’absence du jeu métier interrompent l’évaluation plutôt que de produire des scores fictifs.

### Tests et outils de développement

Le Makefile prévoit :

```bash
make test       # pytest tests/ avec couverture
make lint       # ruff, black --check et mypy
make format     # black
```

Les sources disponibles comprennent des tests de chargeur et d’indexeur. Le Makefile suppose que le dossier `tests/` existe dans le dépôt organisé; il n’est pas présent dans le snapshot aplati reçu.

## Dépendances et génération de `requirements.txt`

`pyproject.toml` déclare Python `>=3.10`, les dépendances d’exécution du projet et deux extras : `db` (SQLAlchemy/PostgreSQL) et `dev` (pytest, couverture, linters et outils). Pour produire un fichier verrouillé reproductible, préférer `pip-tools` plutôt que `pip freeze` :

```bash
# Depuis la racine du dépôt et dans le venv du projet
python -m pip install --upgrade pip pip-tools
pip-compile --resolver=backtracking --extra dev --output-file requirements.txt pyproject.toml
```

Pour inclure aussi l’extra base de données :

```bash
pip-compile --resolver=backtracking --extra dev --extra db --output-file requirements.txt pyproject.toml
```

Alternative avec uv :

```bash
uv pip compile pyproject.toml --extra dev --output-file requirements.txt
# Avec l’extra DB aussi :
uv pip compile pyproject.toml --extra dev --extra db --output-file requirements.txt
```

La cible `make lock` actuelle écrit `requirements-lock.txt`, pas `requirements.txt`; si le nom demandé est `requirements.txt`, utiliser la commande `pip-compile` ci-dessus ou modifier la cible. `pip freeze > requirements.txt` est une photographie de l’environnement actif, pas une résolution à partir de `pyproject.toml`, et n’est pas la méthode recommandée pour bâtir le fichier canonique.

### Points à vérifier dans les dépendances

Les principales bibliothèques utilisées par les sources sont déjà déclarées : `faiss-cpu`, `numpy`, `pandas`, `pydantic`, `python-dotenv`, `ragas`, `langchain-google-genai`, `pydantic-ai`, `logfire`, `google-genai` (et le SDK historique `google-generativeai`), `streamlit`, `PyMuPDF`, Pillow et `openpyxl`. Les extras `dev` déclarent pytest et `pytest-cov`.

À compléter/clarifier avant un verrouillage :

- **`pytesseract`** est importé pour l’OCR PDF mais n’est pas déclaré dans `pyproject.toml`; Tesseract lui-même est un outil système distinct. Si l’OCR est nécessaire, ajouter `pytesseract`.
- `google-genai` n’a pas de borne de version, et les deux SDK Google (nouveau et historique) sont présents. Vérifier le résolveur et idéalement choisir/borner le SDK effectivement supporté par l’installation cible.
- Le dépôt conserve des dépendances qui ne semblent pas requises par les sources présentes (p. ex. `langchain-openai`, `openai`, `rank-bm25`, `easyocr`, `streamlit-feedback`). Leur présence n’est pas une erreur en soi, mais augmente l’installation et peut importer des contraintes inutiles.
- Plusieurs dépendances sont sans version fixe (`pydantic-ai`, `logfire`, `google-genai`, entre autres); produire le lock dans l’environnement cible et le revoir avant diffusion.
- La combinaison `langchain-core==0.3.86` avec `langchain==0.3.23`, `langchain-community==0.3.21` et `langchain-openai==0.3.35` est fortement épinglée et doit être validée par `pip-compile`/uv sur l’interpréteur prévu. Aucun conflit de borne fatal n’a été prouvé ici; ne pas supposer le lock résolu sans lancer le compilateur.

## Dépannage

- **Erreur SSL/certificat :** mettre à jour les certificats (`certifi`) et vérifier proxy/pare-feu. Conserver `DISABLE_SSL_VERIFY=0` en usage normal. Le contournement SSL est une mesure exceptionnelle, pas une solution permanente.
- **Dimension d’embedding incompatible :** vérifier le modèle et la dimension de vecteur effectivement retournée, la constante `EMBEDDING_DIM`, ainsi que la dimension de l’index FAISS existant. Après modification, supprimer/reconstruire l’index et ses métadonnées via `python -m src.ingestion.indexer`. Ne pas mélanger un ancien index et une nouvelle dimension.
- **Index absent ou obsolète :** vérifier que `data/processed/documents.json` existe, puis relancer le chargeur et l’indexeur. Le chemin de l’index est fixé par `src/config.py`.
- **Quota Gemini (429) / service indisponible (503) :** réduire la taille du corpus ou de l’évaluation (`--limit`), espacer les appels (`--min-interval`), attendre le renouvellement du quota et vérifier le projet Google associé à la clé. L’indexeur applique déjà des attentes sur les réponses 429.
- **`ModuleNotFoundError: src...` :** lancer les commandes depuis la racine du dépôt et vérifier que le code est dans les packages `src/ingestion`, `src/rag`, `src/llm`, `src/evaluation`; un snapshot de fichiers tous aplatis ne suffit pas au mode `python -m`.
- **`make app` introuvable :** le Makefile cible `app/GeminiChat.py`, alors que le fichier observé est `GeminiChat.py` à la racine; lancer directement `streamlit run GeminiChat.py` ou corriger la recette.

## Équipe

Équipe projet P10 DSML — noms et rôles des membres à renseigner par l’équipe. Les informations d’équipe présentes dans un ancien README lié à un autre contexte ne sont pas reprises ici, faute de confirmation qu’elles concernent ce projet basket/Gemini.
