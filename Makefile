# Makefile — P10 DSML (RAG Mistral + Agent SQL NBA/SQLite)
# Utilise GNU make ; s'assurer que python, pip et pytest sont dans le PATH.

.PHONY: help install install-db setup model data vectorstore ollama-pull db db-load sql test evaluate app lint format lock clean all

help:
	@echo "=== P10 DSML - Commandes disponibles ==="
	@echo "  make install      - Installer le projet + dépendances dev"
	@echo "  make install-db   - Installer les dépendances pour l’ingestion Excel vers SQLite"
	@echo "  make setup        - install + install-db"
	@echo "  make model        - Télécharger le modèle local multilingual-e5-base"
	@echo "--- Pipeline RAG (hérité) ---"
	@echo "  make data         - Ingérer les documents puis construire l'index"
	@echo "  make vectorstore  - (Re)construire le vector store FAISS"
	@echo "  make evaluate     - Évaluer le RAG avec RAGAS"
	@echo "  make app          - Lancer l'interface Streamlit"
	@echo "--- Base NBA (SQLite : data/processed/nba.db) ---"
	@echo "  make db-load      - Créer le schéma si besoin et importer le classeur Excel"
	@echo "  make db           - Alias de db-load"
	@echo "  make sql          - Tester l'agent SQL en lecture seule sur la base SQLite"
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
	python -m src.evaluation.evaluate_ragas --mode hybrid --db data/processed/nba.db

app:
	python -m streamlit run app/GeminiChat.py

# --- Base de données NBA (SQLite) ---
db-load:
	python database/load_excel_to_db.py --db data/processed/nba.db

db: db-load

sql:
	python database/sql_tool.py --db data/processed/nba.db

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
