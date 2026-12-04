"""Branches résiduelles hors-ligne des composants transverses du pipeline."""
import json
import logging
import os
from types import SimpleNamespace

import numpy as np
import pytest
from src import config, observability as obs, ssl_bypass as ssl
from src.ingestion import indexer
from src.llm import embeddings
from src.rag import vector_store as vs


def test_embedding_provider_validation_and_local_query(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "unexpected")
    with pytest.raises(ValueError, match="Fournisseur"):
        embeddings.get_embeddings(["x"])
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 2)
    seen = {}
    class Model:
        def encode(self, texts, **kwargs):
            seen["texts"] = texts
            return np.array([[3, 4]])
    monkeypatch.setattr(embeddings, "_local_embedding_model", lambda: Model())
    assert embeddings.get_embeddings(["query"], kind="query") == [[3.0, 4.0]]
    assert seen["texts"] == ["query: query"]
    monkeypatch.setattr(embeddings, "_local_embeddings", lambda *args: [[1]])
    with pytest.raises(ValueError, match="Dimension"):
        embeddings.get_embeddings(["x"])
    monkeypatch.setattr(embeddings, "_local_embeddings", lambda *args: [])
    with pytest.raises(ValueError, match="Nombre d'embeddings"):
        embeddings.get_embeddings(["x"])


def test_indexer_stops_on_invalid_file_and_empty_chunks(monkeypatch, tmp_path):
    path = tmp_path / "items.json"
    path.write_text(json.dumps([{"text": "This is a long enough valid document", "source": "s"}]))
    monkeypatch.setattr(indexer, "chunk_documents", lambda docs: [{"text": ""}, "bad"])
    with pytest.raises(ValueError, match="Aucun chunk"):
        indexer.run_indexing(path)
    path.write_text("not json")
    with pytest.raises(json.JSONDecodeError):
        indexer.run_indexing(path)


def test_vector_store_quota_preserves_incremental_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EMBEDDING_DIM", 2)
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "test")
    monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "FAISS_INDEX_FILE", tmp_path / "index" / "faiss.bin")
    monkeypatch.setattr(config, "METADATA_FILE", tmp_path / "index" / "metadata.json")
    monkeypatch.setattr(config, "EMBEDDING_BATCH_SIZE", 1)
    monkeypatch.setattr(config, "EMBEDDING_BATCH_DELAY_S", 0)
    store = vs.VectorStoreManager()
    calls = [0]
    def embed(texts, kind):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return [[1, 0]]
    monkeypatch.setattr(vs, "get_embeddings", embed)
    assert store.create_index_from_documents([{"text": "first passage"}, {"text": "second passage"}]) is False
    cache = json.loads((tmp_path / "processed" / "embeddings_cache.json").read_text())
    assert len(cache["vectors"]) == 1
    assert store.index is None


def test_vector_store_bad_metadata_and_score_cutoff(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EMBEDDING_DIM", 2)
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "test")
    monkeypatch.setattr(config, "FAISS_INDEX_FILE", tmp_path / "index.bin")
    monkeypatch.setattr(config, "METADATA_FILE", tmp_path / "metadata.json")
    monkeypatch.setattr(config, "SEARCH_K", 2)
    store = vs.VectorStoreManager()
    with pytest.raises(ValueError, match=r"min_score doit être une valeur finie ou None\."):
        store.search("q", min_score=float("inf"))
    config.FAISS_INDEX_FILE.write_bytes(b"index")
    config.METADATA_FILE.write_text("[]")
    with pytest.raises(ValueError, match="Métadonnées"):
        store.load()
    monkeypatch.setattr(vs.faiss, "read_index", lambda path: SimpleNamespace(d=3))
    config.METADATA_FILE.write_text(json.dumps({"embedding_model": store.model_name, "documents": []}))
    with pytest.raises(ValueError, match="Dimension d'index"):
        store.load()


def test_observability_exceptions_and_ssl_offline_config(monkeypatch, tmp_path):
    class Manager:
        def __enter__(self): return "active"
        def __exit__(self, exc_type, exc, tb):
            assert exc_type is RuntimeError
            return False
    class Logfire:
        def configure(self, **kwargs): pass
        def span(self, *args, **kwargs): return Manager()
    monkeypatch.setattr(obs, "_logfire", Logfire())
    monkeypatch.setattr(obs, "_configured", False)
    with pytest.raises(RuntimeError):
        with obs.span("unit"): raise RuntimeError("expected")
    monkeypatch.setattr(config, "EMBEDDING_LOCAL_DIR", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    ssl.configure_huggingface_offline()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    monkeypatch.setattr(config, "EMBEDDING_LOCAL_DIR", str(tmp_path / "absent"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    ssl.configure_huggingface_offline()
    assert "HF_HUB_OFFLINE" not in os.environ
    # Confirm the public operation is idempotent and still forces its documented env policy.
    monkeypatch.setattr(ssl, "_patch_ssl_module", lambda: None)
    monkeypatch.setattr(ssl, "_patch_urllib3", lambda: None)
    monkeypatch.setattr(ssl, "_patch_requests", lambda: None)
    monkeypatch.setattr(ssl, "_patch_httpx", lambda: None)
    monkeypatch.setattr(ssl, "_patch_aiohttp", lambda: None)
    ssl.apply_ssl_bypass()
    assert os.environ["PYTHONHTTPSVERIFY"] == "0"
