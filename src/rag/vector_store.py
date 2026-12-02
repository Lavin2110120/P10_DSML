"""FAISS vector store using the project's configured embedding provider."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src import config
from src.ingestion.data_loader import normalize_text
from src.llm.embeddings import get_embedding_model_name, get_embeddings
from src.observability import span
from src.ssl_bypass import apply_ssl_bypass

apply_ssl_bypass()
_LOG = logging.getLogger(__name__)


class VectorStoreManager:
    """Create, persist, load, and query a normalized inner-product FAISS index."""

    def __init__(self) -> None:
        self.dimension = int(config.EMBEDDING_DIM)
        self.model_name = get_embedding_model_name()
        self.index: Any | None = None
        self.metadata: list[dict[str, Any]] = []

    @staticmethod
    def _content(doc: dict[str, Any]) -> str:
        return str(doc.get("text") or doc.get("content") or doc.get("page_content") or "")

    def _validate_embeddings(self, vectors: list[list[float]], expected_count: int) -> None:
        if len(vectors) != expected_count:
            raise ValueError(f"Nombre d'embeddings incohérent : {len(vectors)} au lieu de {expected_count}.")
        for i, vector in enumerate(vectors):
            if len(vector) != self.dimension:
                raise ValueError(
                    f"Dimension incohérente pour le vecteur {i}: {len(vector)} au lieu de {self.dimension}. "
                    "Vérifiez le modèle et réindexez."
                )

    def create_index_from_documents(self, documents: list[dict[str, Any]]) -> bool:
        """Build the FAISS index; preserve cache data if a provider quota is reached."""
        texts = [normalize_text(self._content(doc)) for doc in documents]
        if not texts or any(not text for text in texts):
            raise ValueError("Aucun chunk non vide à indexer.")
        cache_file = Path(config.DATA_PROCESSED_DIR) / "embeddings_cache.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file = Path(config.METADATA_FILE)
        if metadata_file.exists():
            try:
                old = json.loads(metadata_file.read_text(encoding="utf-8"))
                old_model = old.get("embedding_model") if isinstance(old, dict) else None
                if old_model and old_model != self.model_name:
                    _LOG.info("Modèle changé (%s → %s) : réindexation complète.", old_model, self.model_name)
            except (OSError, json.JSONDecodeError):
                _LOG.warning("Anciennes métadonnées d'index illisibles; la création continue.")
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
        except (OSError, json.JSONDecodeError):
            cache = {}
        valid_cache = cache.get("vectors", {}) if isinstance(cache, dict) and cache.get("model") == self.model_name else {}
        vectors_by_key: dict[str, list[float]] = {
            key: vector for key, vector in valid_cache.items()
            if isinstance(key, str) and isinstance(vector, list) and len(vector) == self.dimension
        }
        keys = [hashlib.sha256((self.model_name + "\0" + text).encode("utf-8")).hexdigest() for text in texts]
        missing_texts: list[str] = []
        missing_keys: list[str] = []
        for key, text in zip(keys, texts):
            if key not in vectors_by_key:
                missing_keys.append(key)
                missing_texts.append(text)
        batch_size = max(1, int(getattr(config, "EMBEDDING_BATCH_SIZE", getattr(config, "BATCH_SIZE", 20))))
        _LOG.info("Génération des embeddings : %d segments, %d à calculer.", len(texts), len(missing_texts))
        for start in range(0, len(missing_texts), batch_size):
            batch = missing_texts[start:start + batch_size]
            try:
                with span("rag.embed_passages", batch_size=len(batch), provider=config.EMBEDDING_PROVIDER):
                    vectors = get_embeddings(batch, kind="passage")
                self._validate_embeddings(vectors, len(batch))
            except Exception as exc:
                status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                detail = f"{exc} {getattr(exc, 'status', '')} {getattr(exc, 'message', '')} {getattr(exc, 'body', '')}"
                if status == 429 or "429" in detail or "RESOURCE_EXHAUSTED" in detail.upper():
                    temp_cache = cache_file.with_suffix(cache_file.suffix + ".tmp")
                    temp_cache.write_text(
                        json.dumps({"model": self.model_name, "vectors": vectors_by_key}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    temp_cache.replace(cache_file)
                    _LOG.warning(
                        "Quota Gemini atteint après épuisement des retries. Cache incrémental conservé (%d/%d embeddings); "
                        "relancez make data plus tard, les vecteurs déjà calculés seront réutilisés.",
                        len(vectors_by_key), len(texts),
                    )
                    return False
                raise
            for key, vector in zip(missing_keys[start:start + batch_size], vectors):
                vectors_by_key[key] = vector
            temp_cache = cache_file.with_suffix(cache_file.suffix + ".tmp")
            temp_cache.write_text(
                json.dumps({"model": self.model_name, "vectors": vectors_by_key}, ensure_ascii=False),
                encoding="utf-8",
            )
            temp_cache.replace(cache_file)
            _LOG.info("Lot d'embeddings enregistré : %d/%d", min(start + batch_size, len(missing_texts)), len(missing_texts))
            if start + batch_size < len(missing_texts) and config.EMBEDDING_BATCH_DELAY_S > 0:
                time.sleep(float(config.EMBEDDING_BATCH_DELAY_S))

        embeddings = [vectors_by_key[key] for key in keys]
        self._validate_embeddings(embeddings, len(texts))
        matrix = np.asarray(embeddings, dtype="float32")
        faiss.normalize_L2(matrix)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(matrix)
        self.metadata = documents
        self.save()
        cache_file.unlink(missing_ok=True)
        _LOG.info("Index créé : %d vecteurs (%s).", self.index.ntotal, self.model_name)
        return True

    def save(self) -> None:
        if self.index is None:
            raise RuntimeError("Aucun index en mémoire à sauvegarder.")
        Path(config.FAISS_INDEX_FILE).parent.mkdir(parents=True, exist_ok=True)
        Path(config.METADATA_FILE).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(config.FAISS_INDEX_FILE))
        payload = {"embedding_model": self.model_name, "dimension": self.dimension, "documents": self.metadata}
        Path(config.METADATA_FILE).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        index_file, metadata_file = Path(config.FAISS_INDEX_FILE), Path(config.METADATA_FILE)
        if not index_file.exists() or not metadata_file.exists():
            raise FileNotFoundError("Index ou métadonnées absents. Lancez src.ingestion.indexer d'abord.")
        payload = json.loads(metadata_file.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Métadonnées sans nom de modèle d'embedding; réindexez pour garantir la compatibilité.")
        stored_model = payload.get("embedding_model")
        if stored_model and stored_model != self.model_name:
            raise ValueError(f"L'index utilise {stored_model}, mais la configuration utilise {self.model_name}. Réindexez complètement.")
        self.metadata = payload.get("documents", [])
        self.index = faiss.read_index(str(index_file))
        if self.index.d != self.dimension:
            raise ValueError(f"Dimension d'index incompatible : {self.index.d} vs {self.dimension}. Réindexez !")

    def search(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve similar chunks, optionally excluding scores below a cutoff.

        ``None`` uses the project's optional MIN_SIMILARITY_SCORE setting; when
        absent, 0.0 is used (non-negative cosine similarity). Existing callers
        that pass only ``query`` and/or ``top_k`` remain compatible.
        """
        k = int(config.SEARCH_K if top_k is None else top_k)
        if k < 1:
            raise ValueError("top_k doit être un entier positif.")
        cutoff = getattr(config, "MIN_SIMILARITY_SCORE", 0.0) if min_score is None else min_score
        if cutoff is not None:
            cutoff = float(cutoff)
            if not np.isfinite(cutoff):
                raise ValueError("min_score doit être une valeur finie ou None.")
        with span("rag.faiss_search", top_k=k, min_score=cutoff) as trace:
            results = self._search_uninstrumented(query, k, cutoff)
            if trace is not None and hasattr(trace, "set_attribute"):
                trace.set_attribute("result_count", len(results))
            return results

    def _search_uninstrumented(
        self, query: str, top_k: int, min_score: float | None = None
    ) -> list[dict[str, Any]]:
        if self.index is None:
            self.load()
        vectors = get_embeddings([query], kind="query")
        self._validate_embeddings(vectors, 1)
        query_vector = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(query_vector)
        scores, indices = self.index.search(query_vector, top_k)
        results: list[dict[str, Any]] = []
        for score, index in zip(scores[0], indices[0]):
            if index == -1 or index >= len(self.metadata):
                continue
            similarity = float(score)
            if min_score is not None and similarity < min_score:
                continue
            chunk = dict(self.metadata[index])
            chunk["score"] = similarity
            results.append(chunk)
        return results
