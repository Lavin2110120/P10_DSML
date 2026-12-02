# SportSee P10 — Assistant RAG NBA

Prototype d’assistant documentaire pour explorer les archives NBA de SportSee en langage naturel. Ce dépôt correspond au socle technique évalué à la **fin de l’étape 1** du projet OpenClassrooms : ingestion de documents, recherche vectorielle FAISS, génération de réponses avec Gemini et mesure de la baseline avec RAGAS. À ce stade, l’assistant documentaire n’est pas encore un système de questions-réponses SQL intégré.

> **Résultats de la baseline.** L’export complet disponible comporte 30 questions et est détaillé dans [`RAPPORT_ETAPE_1_AUDIT_RAG.md`](RAPPORT_ETAPE_1_AUDIT_RAG.md). Les métriques montrent une fidélité élevée (0,9308), mais une pertinence de réponse moyenne faible (0,2324), une précision contextuelle très basse (0,0167) et un rappel contextuel nul. Les observations sur les limites de retrieval et la distinction entre exports sont dans le rapport d’audit.

## Sommaire

- [Contexte et périmètre](#contexte-et-périmètre)
- [Architecture](#architecture)
- [Structure du dépôt](#structure-du-dépôt)
- [Installation et configuration](#installation-et-configuration)
- [Pipeline de données et indexation](#pipeline-de-données-et-indexation)
- [Lancer l’assistant](#lancer-lassistant)
- [Évaluer avec RAGAS](#évaluer-avec-ragas)
- [Baseline de l’étape 1](#baseline-de-létape-1)
- [Feuille de route](#feuille-de-route)
- [Sécurité et limites connues](#sécurité-et-limites-connues)

## Contexte et périmètre

Le besoin métier est de permettre aux entraîneurs et analystes de retrouver des informations dans des documents de basket sans connaître leur emplacement. La difficulté va de la recherche factuelle dans un texte à l’analyse de données tabulaires, aux agrégations et aux demandes mêlant sources textuelles et données structurées.

Le jalon présent couvre le **RAG documentaire** : ingestion de fichiers texte, PDF et Excel, découpage et indexation, recherche des passages pertinents, réponse générée, affichage des sources et évaluation. L’agent SQL et les comparaisons avant/après sont des extensions des étapes suivantes. Le dépôt inclut déjà des briques d’ingestion Excel/SQLite et des cibles de commandes associées, mais elles ne constituent pas une intégration SQL du chat baseline présenté ici.

## Architecture

1. **Ingestion (`src/ingestion/data_loader.py`)** — lecture récursive des `.txt`, `.pdf` et `.xlsx` présents dans `data/raw/`. Extraction du texte PDF par PyMuPDF, avec OCR de secours si disponible; conversion d’une ligne Excel en texte champ-valeur; normalisation et métadonnées de provenance.
2. **Contrats et découpage (`src/models.py`, `src/ingestion/data_loader.py`)** — validation des documents/chunks avec Pydantic v2; suppression des doublons, regroupement de textes courts par source, puis découpe par caractères avec préférences pour les limites de phrases/mots. Paramètres par défaut : `CHUNK_SIZE=3000`, `CHUNK_OVERLAP=300`.
3. **Embeddings et index (`src/llm/embeddings.py`, `src/ingestion/indexer.py`, `src/rag/vector_store.py`)** — embeddings via le fournisseur configuré (Gemini par défaut; option E5 local), normalisation des vecteurs et index FAISS `IndexFlatIP` en produit scalaire après normalisation. Index et métadonnées persistés dans `vector_db/`; la cohérence du modèle et de la dimension est contrôlée au chargement. Recherche top-k, 3 par défaut.
4. **Génération (`src/llm/gemini_client.py`, `src/llm/structured_rag.py`, `app/GeminiChat.py`)** — question et chunks récupérés transmis au client Gemini; instruction de répondre en français et de reconnaître une insuffisance de contexte. Les sources et réponses structurées sont validées avec Pydantic. L’interface Streamlit expose les sources consultées.
5. **Observabilité (`src/observability.py`)** — spans Logfire facultatifs autour des étapes d’ingestion, embeddings, recherche et évaluation. Le fonctionnement retombe sur un no-op si le SDK n’est pas disponible ou si la configuration échoue; envoi à Logfire si un token est configuré.
6. **Évaluation (`src/evaluation/evaluate_ragas.py`)** — génération/récupération par question, cache de réponses, limitation et reprises sur quota, puis métriques RAGAS et export des scores individuels et agrégés par catégorie.

### Structure utile

```text
.
├── app/
│   ├── GeminiChat.py              # Interface Streamlit du chat RAG
│   └── GeminiChat_sql.py          # Variante SQL présente dans le dépôt
├── data/
│   ├── raw/                       # Documents sources à indexer
│   ├── processed/                 # Corpus JSON et données dérivées
│   └── evaluation/                # Questions, caches et résultats RAGAS
├── database/                      # Schéma et outils de données structurées/SQL
├── docs/                          # Documentation projet
├── reports/                       # Rapports et entrées d’évaluation
├── src/
│   ├── config.py                  # Configuration et chemins
│   ├── models.py                  # Modèles Pydantic Document, Chunk, RAGAnswer
│   ├── observability.py           # Traces Logfire facultatives
│   ├── ssl_bypass.py              # Politique TLS actuelle (voir sécurité)
│   ├── ingestion/                 # Chargeur et indexeur
│   ├── llm/                       # Client Gemini, embeddings, RAG structuré
│   ├── rag/vector_store.py        # Index FAISS et recherche
│   └── evaluation/evaluate_ragas.py# Évaluation RAGAS
├── tests/                         # Tests pytest
├── vector_db/                     # Index FAISS et métadonnées générés
├── pyproject.toml                 # Dépendances, extras, outils et pytest
└── Makefile                       # Commandes de développement
```

Les fichiers dérivés (corpus, index, journaux et résultats d’évaluation) sont produits à l’exécution; les entrées attendues sont à déposer dans `data/raw/` et le jeu d’évaluation est configurable.

## Installation et configuration

Prérequis : Python **3.10 ou plus**, GNU Make pour les commandes Makefile, et une clé Gemini valide. Les dépendances principales et leurs versions sont décrites dans `pyproject.toml`.

```bash
# Depuis la racine du dépôt
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Installation des extras consacrés aux utilitaires d’ingestion SQL/Excel, si nécessaires :

```bash
python -m pip install -e ".[db]"
# ou les cibles correspondantes du Makefile :
make install
make install-db
```

`make setup` enchaîne `install` et `install-db`. Pour utiliser les commandes Makefile dans un environnement propre, vérifiez que `python` pointe vers le venv activé. `pyproject.toml` déclare `pytest`, Ruff, Black et mypy dans l’extra `dev`.

Créer `.env` à la racine, sans versionner de secrets :

```dotenv
GEMINI_API_KEY=votre_cle_google_genai
# Variables facultatives — les valeurs suivantes correspondent aux défauts du code :
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_JUDGE_MODEL=gemini-3.5-flash-lite
EMBEDDING_PROVIDER=gemini
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
CHUNK_SIZE=3000
CHUNK_OVERLAP=300
TOP_K=3
LOGFIRE_TOKEN=
```

`GOOGLE_API_KEY` est aussi accepté comme alias de la clé Gemini. En l’absence de `GEMINI_API_KEY`, le code peut lire `GOOGLE_API_KEY`. `LOGFIRE_TOKEN` est facultatif. Ne copiez jamais une clé réelle dans un README, un fichier versionné ou un rapport. D’autres chemins et paramètres (dossiers de données, temporisation et reprise, nombre de workers) sont définis dans `src/config.py` et peuvent être surchargés par variables d’environnement.

Le fournisseur d’embeddings est **Gemini par défaut** (`gemini-embedding-001`, dimension configurée 3072). Le mode `local` est également prévu avec `intfloat/multilingual-e5-base` (dimension 768); un index doit être reconstruit après changement de fournisseur ou de modèle. `make model` propose de télécharger/sauvegarder le modèle E5 local; ce parcours nécessite les dépendances correspondantes, en plus de la configuration de l’application.

## Pipeline de données et indexation

1. Déposer les sources prises en charge (`.txt`, `.pdf`, `.xlsx`) sous `data/raw/`. Les PDF sont extraits par page; si le texte est absent, le chargeur essaie un OCR facultatif. Les feuilles Excel sont converties en documents ligne par ligne.
2. Produire le corpus normalisé et construire l’index :

   ```bash
   make data
   ```

   La cible appelle le chargeur puis l’indexeur. Celui-ci valide chaque document/chunk, applique les paramètres de découpage, calcule ou réutilise les embeddings en cache, puis écrit l’index FAISS et ses métadonnées. Le cache d’embeddings permet de reprendre une indexation interrompue par des quotas.

3. Pour reconstruire uniquement le store (selon le sous-commandeur disponible dans le projet) :

   ```bash
   make vectorstore
   ```

Les fichiers attendus par défaut comprennent `data/processed/documents.json`, `vector_db/faiss_index.bin` et `vector_db/metadata.json`. Ne réutilisez pas un index d’un modèle d’embedding différent : le code compare le modèle et la dimension au chargement.

## Lancer l’assistant

Après configuration de `.env` et construction/présence d’un index compatible :

```bash
make app
# équivalent :
python -m streamlit run app/GeminiChat.py
```

L’application affiche le chat RAG, conserve les échanges de session et présente les sources récupérées. Pour les tests et contrôles de qualité du dépôt :

```bash
make test
make lint
```

## Évaluer avec RAGAS

Le jeu d’évaluation CSV doit comporter au minimum `question`; le chargeur prend `ground_truth_expected` (ou les alias `ground_truth`/`reference`) et la catégorie en option. Le fichier par défaut est `data/evaluation/questions_metier.csv`.

```bash
make evaluate
# équivalent :
python -m src.evaluation.evaluate_ragas

# options de diagnostic/sous-ensemble du script :
python -m src.evaluation.evaluate_ragas --help
python -m src.evaluation.evaluate_ragas --categories simple complexe
python -m src.evaluation.evaluate_ragas --limit 5 --resume
```

Les quatre métriques exportées sont `faithfulness`, `answer_relevancy`, `context_precision` et `context_recall`. Le script produit un CSV par question et un export agrégé par catégorie dans `data/evaluation/`, conserve les lignes en erreur et gère cache/reprise. Pour une comparaison reproductible, consigner aussi le corpus/index, les versions de bibliothèques, les modèles réellement actifs, les paramètres top-k et les références. Le détail et les réserves sur les exports livrés sont dans le [rapport d’audit](RAPPORT_ETAPE_1_AUDIT_RAG.md).

## Baseline de l’étape 1

Les nombres ci-dessous proviennent de l’export complet `ragas_scores(1).csv` (30 lignes, 30 statuts `ok`), recoupé avec `ragas_scores_par_categorie.csv`. Les données brutes et l’explication des écarts d’exports figurent dans le rapport d’audit.

| Mesure | Moyenne | Médiane |
|---|---:|---:|
| Faithfulness | 0,9308 | 1,0000 |
| Answer relevancy | 0,2324 | 0,0000 |
| Context precision | 0,0167 | 0,0000 |
| Context recall | 0,0000 | 0,0000 |

La fidélité élevée doit être lue avec prudence : beaucoup de réponses s’abstiennent correctement lorsque le contexte manque, tandis que les métriques de pertinence des réponses et de récupération sont faibles. Les contextes observés sont fréquemment des lignes Excel/statistiques sans les commentaires ou passages Reddit attendus.

## Feuille de route

### Étape 2 — Données structurées et SQL

- Fiabiliser l’ingestion Excel vers un schéma tabulaire/SQLite contrôlé par Pydantic et conserver les rejets de validation.
- Connecter le SQL Tool à l’assistant avec routage explicite entre recherche documentaire et requête structurée, garde-fous et explication des résultats.
- Améliorer le traitement Excel : types, noms métier des colonnes, dictionnaire de données, filtres et agrégations déterministes.
- Réexaminer l’indexation documentaire, les métadonnées de sources et l’ordre des chunks; mesurer les changements avant de les généraliser.

### Étape 3 — Évaluation avant/après

- Rejouer le même jeu de questions et conserver les références, le protocole, les modèles et paramètres.
- Comparer baseline RAG et système RAG+SQL par catégorie et par capacité (retrieval, abstention, calcul, exactitude numérique).
- Ajouter vérification manuelle et tests déterministes SQL; analyser les erreurs et présenter une comparaison avant/après sans confondre un score de fidélité avec l’exactitude métier.

## Sécurité et limites connues

`src/ssl_bypass.py` est présent et désactive globalement la vérification TLS pour plusieurs clients HTTP; `config.py` active explicitement cette politique. C’est une faiblesse de sécurité importante (risque d’interception des échanges), à réserver à un environnement contrôlé et à remplacer par une configuration de certificats valide avant tout déploiement. Garder les secrets dans `.env`, hors contrôle de version.

Le prototype reste dépendant d’un service Gemini et de son quota; l’indexation/la génération peuvent être retardées par des erreurs transitoires. Enfin, un score RAGAS ne suffit pas à établir l’exactitude opérationnelle : examiner les sources, références et erreurs par cas d’usage.
