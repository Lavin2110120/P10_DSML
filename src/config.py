"""Configuration Gemini et embeddings locaux du projet sportsee-rag."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from .ssl_bypass import apply_ssl_bypass, configure_huggingface_offline

# La politique demandée est globale : appliquer TLS bypass avant tout client réseau.
apply_ssl_bypass()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _path(name: str, default: Path) -> Path:
    value = _env(name)
    if value is None:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


GEMINI_API_KEY = _env("GEMINI_API_KEY", _env("GOOGLE_API_KEY"))
GOOGLE_API_KEY = GEMINI_API_KEY  # Alias utilisé par les intégrations Google.
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_JUDGE_MODEL = _env("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = _env("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
MODEL_NAME = GEMINI_MODEL
GENERATION_MODEL = GEMINI_MODEL

# Les modèles d'embedding restent indépendants des LLM : E5 local est conservé.
EMBEDDING_PROVIDER = (_env("EMBEDDING_PROVIDER", "gemini") or "gemini").lower()
if EMBEDDING_PROVIDER not in {"local", "gemini"}:
    raise ValueError("EMBEDDING_PROVIDER doit valoir 'local' ou 'gemini'.")
EMBEDDING_MODEL_LOCAL = _env("EMBEDDING_MODEL_LOCAL", "intfloat/multilingual-e5-base")
_local_candidate = _path("EMBEDDING_LOCAL_DIR", PROJECT_ROOT / "models" / "multilingual-e5-base")
EMBEDDING_LOCAL_DIR = _local_candidate if _local_candidate.is_dir() else None
EMBEDDING_MODEL = str(EMBEDDING_LOCAL_DIR or EMBEDDING_MODEL_LOCAL)
GEMINI_EMBEDDING_DIM = int(_env("GEMINI_EMBEDDING_DIM", "3072") or "3072")
EMBEDDING_DIM = 768 if EMBEDDING_PROVIDER == "local" else GEMINI_EMBEDDING_DIM
EMBEDDING_MODEL_NAME = EMBEDDING_MODEL if EMBEDDING_PROVIDER == "local" else GEMINI_EMBEDDING_MODEL

DISABLE_SSL_VERIFY = True  # Politique TLS globale explicitement demandée.
DATA_DIR = _path("DATA_DIR", PROJECT_ROOT / "data")
DATA_RAW_DIR = _path("DATA_RAW_DIR", DATA_DIR / "raw")
RAW_DATA_DIR = DATA_RAW_DIR
DATA_PROCESSED_DIR = _path("DATA_PROCESSED_DIR", DATA_DIR / "processed")
PROCESSED_DATA_DIR = DATA_PROCESSED_DIR
EVALUATION_DIR = _path("EVALUATION_DIR", DATA_DIR / "evaluation")
QUESTIONS_FILE = EVALUATION_DIR / "questions_metier.csv"
ANSWERS_CACHE_FILE = EVALUATION_DIR / "answers_cache.jsonl"
SCORES_CSV = EVALUATION_DIR / "ragas_scores.csv"
SCORES_JSON = EVALUATION_DIR / "ragas_scores.json"
CATEGORY_SCORES_CSV = EVALUATION_DIR / "ragas_scores_par_categorie.csv"
REPORTS_DIR = _path("REPORTS_DIR", PROJECT_ROOT / "reports")
RAGAS_INPUT_FILE = REPORTS_DIR / "ragas_input.csv"
VECTOR_DB_DIR = _path("VECTOR_DB_DIR", PROJECT_ROOT / "vector_db")
FAISS_INDEX_FILE = VECTOR_DB_DIR / "faiss_index.bin"
METADATA_FILE = VECTOR_DB_DIR / "metadata.json"
LOGS_DIR = _path("LOGS_DIR", PROJECT_ROOT / "logs")
LOG_DIR = LOGS_DIR
LOG_FILE = LOGS_DIR / "app.log"
DATABASE_DIR = PROJECT_ROOT / "database"
EXCEL_PATH = _path("EXCEL_PATH", DATA_RAW_DIR / "regular NBA.xlsx")
for _directory in (DATA_PROCESSED_DIR, EVALUATION_DIR, VECTOR_DB_DIR, LOGS_DIR, REPORTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = int(_env("CHUNK_SIZE", "3000") or "3000")
CHUNK_OVERLAP = int(_env("CHUNK_OVERLAP", "300") or "300")
SEARCH_K = int(_env("TOP_K", _env("SEARCH_K", "3")) or "3")
# Contrôle du débit Gemini pour éviter les quotas par minute.
EMBEDDING_BATCH_SIZE = max(1, int(_env("EMBEDDING_BATCH_SIZE", "20") or "20"))
EMBEDDING_BATCH_DELAY_S = max(0.0, float(_env("EMBEDDING_BATCH_DELAY_S", "1.5") or "1.5"))
EMBEDDING_MAX_RETRIES = max(0, int(_env("EMBEDDING_MAX_RETRIES", "5") or "5"))
EMBEDDING_RETRY_BASE_DELAY_S = max(0.0, float(_env("EMBEDDING_RETRY_BASE_DELAY_S", "2") or "2"))
# Compatibilité avec les autres traitements batchs du projet.
BATCH_SIZE = int(_env("BATCH_SIZE", str(EMBEDDING_BATCH_SIZE)) or str(EMBEDDING_BATCH_SIZE))
RAGAS_TIMEOUT = int(_env("RAGAS_TIMEOUT", "600") or "600")
RAGAS_MAX_WORKERS = max(1, int(_env("RAGAS_MAX_WORKERS", "2") or "2"))
RAGAS_MAX_QUESTIONS = max(0, int(_env("RAGAS_MAX_QUESTIONS", "0") or "0"))
RAGAS_MAX_RETRIES = int(_env("RAGAS_MAX_RETRIES", "3") or "3")
RAGAS_CACHE_FILE = _path("RAGAS_CACHE_FILE", EVALUATION_DIR / "ragas_answers_cache.json")
GEMINI_TIMEOUT = float(_env("GEMINI_TIMEOUT", "120") or "120")

# Vérifier aussi le modèle HF local une fois les constantes configurées.
configure_huggingface_offline()

# Configuration SQL/ingestion NBA (les secrets et URL restent dans .env).
DATABASE_PATH = _path("DATABASE_PATH", DATA_PROCESSED_DIR / "nba.db")
# La base par défaut est SQLite locale ; aucun pilote PostgreSQL n'est requis.
_default_database_url = "sqlite:///" + DATABASE_PATH.as_posix()
_configured_database_url = _env("DATABASE_URL")
DATABASE_URL = (
    _configured_database_url
    if _configured_database_url and _configured_database_url.lower().startswith("sqlite:")
    else _default_database_url
)
SQL_GEMINI_MODEL = _env("SQL_GEMINI_MODEL", "gemini-3.5-flash-lite")
SQL_MAX_LIMIT = max(1, int(_env("SQL_MAX_LIMIT", "100") or "100"))
REJECTS_CSV_PATH = str(_path("REJECTS_CSV_PATH", DATA_PROCESSED_DIR / "rejects.csv"))
