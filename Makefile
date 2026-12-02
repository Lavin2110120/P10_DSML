# Makefile — P10 DSML (RAG Mistral + Agent SQL NBA/PostgreSQL)
# Utilise GNU make ; s'assurer que python, pip et pytest sont dans le PATH.

.PHONY: help install install-db setup model data vectorstore db db-init db-load db-load-dry db-check sql test evaluate app lint format lock clean all

help:
	@echo "=== P10 DSML - Commandes disponibles ==="
	@echo "  make install      - Installer le projet + dépendances dev"
	@echo "  make install-db   - Installer les dépendances PostgreSQL (sqlalchemy, psycopg2)"
	@echo "  make setup        - install + install-db"
	@echo "  make model        - Télécharger le modèle local multilingual-e5-base"
	@echo "--- Pipeline RAG (hérité) ---"
	@echo "  make data         - Ingérer les documents puis construire l'index"
	@echo "  make vectorstore  - (Re)construire le vector store FAISS"
	@echo "  make evaluate     - Évaluer le RAG avec RAGAS"
	@echo "  make app          - Lancer l'interface Streamlit"
	@echo "--- Pipeline Base NBA (PostgreSQL) ---"
	@echo "  make db-init      - Créer le schéma nba (database/nba_db_createdb.sql)"
	@echo "  make db-load-dry  - Ingestion Excel en simulation (--dry-run)"
	@echo "  make db-load      - Ingestion Excel réelle dans nba_db"
	@echo "  make db-check     - Afficher le nombre de lignes des tables nba.*"
	@echo "  make db           - db-init + db-load + db-check"
	@echo "  make sql          - Tester l'agent SQL (src.tools.sql_tool) [étape suivante]"
	@echo "--- Qualité ---"
	@echo "  make test         - pytest avec couverture"
	@echo "  make lint         - ruff + black --check + mypy"
	@echo "  make format       - black"
	@echo "  make lock         - pip-compile"
	@echo "  make clean        - Nettoyer caches et couverture"
	@echo "  make all          - install → data → vectorstore → test"

install:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev]"

install-db:
	python -m pip install --upgrade pip setuptools wheel
	python -m pip install -e ".[db]"

setup: install install-db

model:
	python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-base', device='cpu').save('models/multilingual-e5-base')"

data:
	python -m src.ingestion.data_loader
	python -m src.ingestion.indexer

vectorstore:
	python -m src.rag.vector_store

ollama-pull:
	ollama pull mistral:7b-instruct
	ollama pull qwen2.5:7b-instruct

test:
	python -m pytest tests/ --cov=src --cov-report=term-missing

evaluate:
	python -m src.evaluation.evaluate_ragas

app:
	python -m streamlit run app/GeminiChat.py

# --- Base de données NBA ---
DB_PATH ?= data/processed/nba.db
DDL_PATH ?= database/nba_db_createdb.sql
Q ?= Combien de joueurs ?

db-init:
	python -c "import pathlib, sqlite3; p = pathlib.Path('$(DB_PATH)'); p.parent.mkdir(parents=True, exist_ok=True); conn = sqlite3.connect(p); conn.executescript(pathlib.Path('$(DDL_PATH)').read_text(encoding='utf-8')); conn.close(); print(f'Base initialisée : {p}')"

db-load:
	python -m database.load_excel_to_db --db $(DB_PATH) 

db-reset:
	python -m database.load_excel_to_db --db $(DB_PATH) --reset

db: db-init db-load

sql:
	python -m database.sql_tool --db $(DB_PATH) -q "$(Q)"

lint:
	python -m ruff check src app tests
	python -m black --check src app tests
	python -m mypy src app

format:
	python -m black src app tests --line-length 100

lock:
	pip-compile --extra dev pyproject.toml --output-file requirements-lock.txt

clean:
	python -c "import pathlib, shutil; roots=[pathlib.Path('.coverage'), pathlib.Path('htmlcov'), pathlib.Path('.pytest_cache'), pathlib.Path('.mypy_cache'), pathlib.Path('.ruff_cache')]; [shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True) for p in roots]; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"

all: install data vectorstore test
