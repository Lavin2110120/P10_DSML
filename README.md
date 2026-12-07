# SportSee — Assistant IA hybride RAG + SQL

Projet OpenClassrooms **P10 Data Scientist** : assistant d’analyse de performance basketball NBA combinant recherche documentaire (RAG) et interrogation de données structurées (SQL/SQLite). Les questions narratives sont traitées à partir du corpus documentaire; les questions statistiques peuvent être dirigées vers la base NBA.

> **État de l’évaluation :** les résultats comparatifs RAGAS présentés plus bas couvrent deux runs de 30 questions : une baseline entièrement `rag` et un run hybride (16 `rag`, 9 `sql`, 5 `sql_fallback_rag`). Ils ne démontrent pas, à eux seuls, l’exactitude métier de toutes les réponses.

## Architecture et arborescence

```text
.
├── app/
│   └── GeminiChat.py                  # Interface de chat Streamlit
├── database/
│   ├── load_excel_to_db.py             # Import Excel vers SQLite
│   ├── sql_tool.py                     # Agent SQL en lecture seule
│   ├── nba_db_createdb.sql             # DDL du schéma NBA
│   └── nba.db                          # Base SQLite générée (selon configuration)
├── src/
│   ├── config.py                       # Configuration, chemins et variables d’environnement
│   ├── models.py                       # Modèles de données validés
│   ├── observability.py                # Instrumentation Logfire facultative
│   ├── ssl_bypass.py                   # Configuration TLS/Hugging Face
│   ├── ingestion/
│   │   ├── data_loader.py              # Ingestion et préparation des documents
│   │   └── indexer.py                  # Construction de l’index vectoriel
│   ├── llm/
│   │   ├── embeddings.py               # Embeddings Gemini ou modèle local
│   │   ├── gemini_client.py            # Client de génération Gemini
│   │   └── structured_rag.py            # RAG à sortie structurée
│   ├── rag/
│   │   └── vector_store.py             # Recherche et stockage vectoriels FAISS
│   └── evaluation/
│       └── evaluate_ragas.py            # Évaluation RAGAS
├── tests/                              # 21 fichiers de tests (liste ci-dessous)
├── data/
│   ├── raw/                            # Sources brutes (PDF, Excel, etc.)
│   ├── processed/                      # Documents préparés et nba.db
│   ├── vector_store/                   # Artefacts de l’index vectoriel
│   └── evaluation/                     # Questions, caches et résultats RAGAS
├── Makefile
├── pyproject.toml
├── requirements.txt
└── RAPPORT_FINAL_MISE_EN_PLACE_EVALUATION_RAG.md
```

Le module d’import est `database/load_excel_to_db.py` et l’agent SQL est `database/sql_tool.py`. Le fichier DDL du dépôt est `database/nba_db_createdb.sql` (schéma SQL, parfois désigné `schema.sql`); la cible `make db-init` lit ce fichier. La base SQLite générée s’appelle `nba.db`; son chemin par défaut est `data/processed/nba.db`. Les répertoires ou fichiers générés peuvent être absents du dépôt avant le premier traitement.

Les **21 fichiers de tests** :
`test_app_geminichat.py`, `test_chunking.py`, `test_config.py`, `test_data_loader.py`, `test_embeddings.py`, `test_evaluate_ragas.py`, `test_gemini_client.py`, `test_indexer.py`, `test_indexer_extra.py`, `test_load_excel_to_db.py`, `test_models.py`, `test_observability.py`, `test_observability_extra.py`, `test_ragas_adapters.py`, `test_rag_pipeline.py`, `test_sql_tool.py`, `test_ssl_bypass.py`, `test_ssl_bypass_extra.py`, `test_structured_rag.py`, `test_vector_store.py`, `test_vector_store_extra.py`.

## Installation et configuration

Python **3.12+ recommandé** (résultats de tests ci-dessous obtenus avec Python 3.12.8). Le `pyproject.toml` déclare actuellement `requires-python = ">=3.10"`.

```bash
python3.12 -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
make setup
```

`make setup` installe les dépendances du projet et celles de l’import Excel/SQLite. `make install` installe l’extra de développement (`.[dev]`); `make install-db` installe l’extra base de données (`.[db]`).

Créer un fichier `.env` à la racine (ne pas y inscrire de secrets dans Git) :

```dotenv
# Une seule clé Google suffit; GEMINI_API_KEY prend priorité sur GOOGLE_API_KEY
GOOGLE_API_KEY=votre_cle_google
# GEMINI_API_KEY=votre_cle_google
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_JUDGE_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_PROVIDER=gemini
LOGFIRE_TOKEN=

# Chemins personnalisables, facultatifs
EXCEL_PATH=data/raw/regular NBA.xlsx
DATABASE_PATH=data/processed/nba.db
# DATABASE_URL=sqlite:///data/processed/nba.db
```

`GEMINI_API_KEY` et `GOOGLE_API_KEY` sont des alias; le code utilise la clé Gemini si les deux sont renseignées. `EMBEDDING_PROVIDER` accepte `gemini` ou `local`; le modèle local par défaut est `intfloat/multilingual-e5-base`. `LOGFIRE_TOKEN` est facultatif. D’autres réglages disponibles comprennent `TOP_K`/`SEARCH_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RAGAS_MAX_QUESTIONS`, `RAGAS_MAX_WORKERS` et `GEMINI_TIMEOUT`. Les valeurs par défaut sont définies dans `src/config.py`.

> **Sécurité TLS :** le code actuel active un contournement global de la vérification TLS via `ssl_bypass.py`. C’est un risque de sécurité; ne pas considérer cette configuration adaptée à la production sans la corriger.

## Commandes courantes

Exécuter les commandes depuis la racine du dépôt. Les recettes Python du Makefile appellent explicitement `python` ; aucune variable `PYTHON` n’y est définie pour changer cet interpréteur.

| Commande | Action (selon le Makefile) |
|---|---|
| `make help` | Afficher l’aide et les principales cibles |
| `make install` | Mettre à niveau pip et installer le projet avec l’extra `dev` |
| `make install-db` | Mettre à niveau pip/setuptools/wheel et installer l’extra `db` |
| `make setup` | Enchaîner `install` et `install-db` |
| `make model` | Télécharger et enregistrer `intfloat/multilingual-e5-base` en CPU |
| `make data` | Exécuter `src.ingestion.data_loader` puis `src.ingestion.indexer` |
| `make vectorstore` | Exécuter `src.rag.vector_store` pour (re)construire le vector store FAISS |
| `make ollama-pull` | Télécharger les modèles Ollama `mistral:7b-instruct` et `qwen2.5:7b-instruct` |
| `make evaluate` | Exécuter `src.evaluation.evaluate_ragas` |
| `make app` | Lancer Streamlit avec `app/GeminiChat.py` |
| `make db-init` | Exécuter `src.ingestion.init_db` pour initialiser la base NBA |
| `make db-load-dry` | Exécuter l’import Excel avec `--dry-run` |
| `make db-load` | Exécuter l’import Excel dans la base NBA |
| `make db-check` | Exécuter `src.ingestion.check_db` pour afficher le nombre de lignes des tables `nba.*` |
| `make db` | Enchaîner `db-init`, `db-load` et `db-check` |
| `make sql` | Exécuter `database.sql_tool` |
| `make test` | Exécuter pytest sur `tests/` avec couverture de `src` |
| `make lint` | Vérifier Ruff, Black (`--check`) et mypy |
| `make format` | Formater `src`, `app` et `tests` avec Black (longueur de ligne 100) |
| `make lock` | Exécuter pip-compile et écrire `requirements-lock.txt` |
| `make clean` | Supprimer les caches Python/pytest/mypy/ruff et la couverture |
| `make all` | Enchaîner `install`, `data`, `vectorstore` et `test` |

Pour une première exécution typique : configurer `.env`, déposer les sources attendues dans `data/raw/`, puis lancer `make data`, `make db` si l’analyse SQL est nécessaire, et `make app`. `make evaluate` appelle les services configurés et peut consommer des quotas API.

## Tests et qualité

Dernière exécution rapportée : **123 tests passés (100 %)** avec `pytest tests/ --cov=src --cov-report=term-missing`, sous **Python 3.12.8**. La couverture globale de `src/` est de **89 %** (**1 903 statements**, **218 manquants**).

| Module | Couverture |
|---|---:|
| `src/llm/structured_rag.py` | 100 % |
| `src/models.py` | 97 % |
| `src/config.py` | 96 % |
| `src/evaluation/evaluate_ragas.py` | 95 % |
| `src/rag/vector_store.py` | 91 % |
| `src/llm/embeddings.py` | 87 % |
| `src/ingestion/data_loader.py` | 85 % |
| `src/ssl_bypass.py` | 80 % |
| `src/llm/gemini_client.py` | 79 % |
| `src/ingestion/indexer.py` | 78 % |
| `src/observability.py` | 78 % |

Relancer localement avec `make test`. Les chiffres ci-dessus sont les résultats de la dernière exécution communiquée; ils ne représentent pas un test exécuté au moment de la lecture de ce README.

## Synthèse de l’évaluation RAGAS

Comparaison Avant/Après sur **30 questions**; les quatre métriques sont renseignées pour toutes les réponses évaluées. La baseline est le RAG final seul; l’après correspond au routage hybride SQL+RAG.

### Résultats globaux — Avant / Après

| Métrique | Avant — Baseline RAG code final | Après — Hybride SQL+RAG | Évolution |
|---|---:|---:|---:|
| Fidélité (`faithfulness`) | 0.8142 | 0.8884 | +0.0742 |
| Pertinence de réponse (`answer_relevancy`) | 0.6269 | 0.7478 | +0.1209 |
| Précision contextuelle (`context_precision`) | 0.4700 | 0.6952 | +0.2252 |
| Rappel contextuel (`context_recall`) | 0.2833 | 0.3469 | +0.0636 |

### Résultats par catégorie

Moyennes RAGAS par catégorie (F/AR/CP/CR). Les scores sont présentés dans l’ordre fidélité, pertinence de réponse, précision contextuelle et rappel contextuel.

| Catégorie (n) | Avant — Baseline RAG (F / AR / CP / CR) | Après — Hybride SQL+RAG (F / AR / CP / CR) |
|---|---|---|
| Simple (7) | 0.857143 / 0.822681 / 0.535714 / 0.428571 | 0.714286 / 0.652769 / 0.535714 / 0.285714 |
| Complexe (7) | 0.903061 / 0.832887 / 0.626984 / 0.357143 | 0.952381 / 0.831026 / 0.588095 / 0.404762 |
| Bruité (8) | 1.000000 / 0.707588 / 0.746354 / 0.375000 | 0.986111 / 0.814388 / 0.621354 / 0.375000 |
| Hors-périmètre / numérique (8) | 0.512500 / 0.194499 / 0.000000 / 0.000000 | 0.885417 / 0.692281 / 1.000000 / 0.322917 |

### Répartition et scores par route

La baseline utilise uniquement la route RAG. Le run hybride comprend 16 routes `rag`, 9 routes `sql` et 5 routes `sql_fallback_rag`.

| Run / route | n | Fidélité | Pertinence | Précision contexte | Rappel contexte | Erreurs SQL |
|---|---:|---:|---:|---:|---:|---:|
| Baseline RAG code final | 30 | 0.8142 | 0.6269 | 0.4700 | 0.2833 | 0 |
| Hybride · `rag` | 16 | 0.878472 | 0.808913 | 0.664844 | 0.427083 | 0 |
| Hybride · `sql` | 9 | 0.842593 | 0.677836 | 1.000000 | 0.287037 | 0 |
| Hybride · `sql_fallback_rag` | 5 | 1.000000 | 0.679355 | 0.240000 | 0.200000 | 1 |

Les scores globaux progressent sur les quatre métriques avec le parcours hybride, mais ils ne constituent pas un taux d’exactitude métier. Les résultats varient selon les catégories et les routes; les groupes `sql` (n=9) et `sql_fallback_rag` (n=5) sont petits. Une erreur de dialecte SQL `ILIKE`, non pris en charge par SQLite, a été observée dans un fallback RAG. Le gain marqué sur les demandes hors-périmètre/numériques est encourageant, sans valider à lui seul chaque réponse chiffrée. Pour la méthodologie, les cas représentatifs, les limites et les recommandations, consulter le rapport complet [`RAPPORT_FINAL_MISE_EN_PLACE_EVALUATION_RAG.md`](RAPPORT_FINAL_MISE_EN_PLACE_EVALUATION_RAG.md).
