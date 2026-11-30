"""Normalisation, validation et indexation FAISS des documents du corpus."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

try:
    from .. import config
    from ..models import Chunk, Document
    from ..observability import span
    from ..ssl_bypass import apply_ssl_bypass
    from .data_loader import chunk_documents, normalize_text
    from ..rag.vector_store import VectorStoreManager
except ImportError:  # Compatibilité avec l’exécution depuis la racine du dépôt.
    from src import config
    from src.models import Chunk, Document
    from src.observability import span
    from src.ssl_bypass import apply_ssl_bypass
    from src.ingestion.data_loader import chunk_documents, normalize_text
    from src.rag.vector_store import VectorStoreManager

apply_ssl_bypass()

DATA_PROCESSED_DIR = config.DATA_PROCESSED_DIR

_LOG = logging.getLogger(__name__)


def _validated_documents(items: Any) -> list[dict[str, Any]]:
    """Valide et normalise les documents JSON, en ignorant les entrées invalides."""
    if not isinstance(items, list):
        raise ValueError("Le corpus de documents doit être une liste JSON")
    valid: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        try:
            document = Document.model_validate(item)
            document.text = normalize_text(document.text)
            # Revalidation après normalisation: le texte vide n'est pas indexable.
            document = Document.model_validate(document.model_dump(mode="python", exclude_none=True))
            valid.append(document.model_dump(mode="python", exclude_none=True))
        except Exception as exc:
            _LOG.warning("Document %d ignoré : validation impossible (%s)", index, exc)
    return valid


def run_indexing(input_file: str | Path | None = None, limit: int | None = None) -> None:
    source = Path(input_file) if input_file is not None else Path(DATA_PROCESSED_DIR) / "documents.json"
    if not source.is_absolute():
        source = config.PROJECT_ROOT / source
    if not source.exists():
        raise FileNotFoundError(f"{source} non trouvé. Exécutez d'abord data_loader.py !")
    with source.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)

    documents = _validated_documents(raw)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit doit être un entier positif")
        documents = documents[:limit]
    with span("rag.normalize_and_chunk", document_count=len(documents)):
        raw_chunks = chunk_documents(documents)
        chunks: list[dict[str, Any]] = []
        for index, item in enumerate(raw_chunks):
            try:
                chunks.append(Chunk.model_validate(item).model_dump(mode="python", exclude_none=True))
            except Exception as exc:
                _LOG.warning("Chunk %d ignoré : validation impossible (%s)", index, exc)
    _LOG.info("Normalisation et découpage : %d documents -> %d chunks", len(documents), len(chunks))
    print(f"Normalisation et découpage : {len(documents)} documents -> {len(chunks)} chunks")
    if not chunks:
        raise ValueError("Aucun chunk valide à indexer.")

    with span("rag.index_documents", chunk_count=len(chunks)):
        completed = VectorStoreManager().create_index_from_documents(chunks)
    if completed:
        print("✅ Indexation terminée avec le fournisseur d’embeddings configuré !")
    else:
        print("⏸️ Indexation interrompue proprement; relancez-la après réinitialisation du quota.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Indexer le corpus documentaire")
    parser.add_argument("--limit", type=int, default=None, help="Limiter les documents traités")
    parser.add_argument("--input", type=Path, default=None, help="Chemin du corpus JSON")
    args = parser.parse_args()
    run_indexing(input_file=args.input, limit=args.limit)
