"""Additional offline edge coverage for the provider-aware embedding facade."""

import builtins

import pytest

from src import config
from src.llm import embeddings


def test_provider_names_for_gemini_and_unknown_provider(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_EMBEDDING_MODEL", "embed-v-test")
    assert embeddings.get_embedding_model_name() == "gemini:embed-v-test"

    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "unavailable")
    with pytest.raises(ValueError, match="inconnu"):
        embeddings.get_embedding_model_name()
    with pytest.raises(ValueError, match="inconnu"):
        embeddings.get_embeddings(["text"])


def test_invalid_kind_and_blank_input_normalization(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 2)
    seen = {}

    class Model:
        def encode(self, texts, **kwargs):
            seen["texts"] = texts
            seen["kwargs"] = kwargs
            return [[1, 2]]

    monkeypatch.setattr(embeddings, "_local_embedding_model", lambda: Model())
    with pytest.raises(ValueError, match="kind"):
        embeddings.get_embeddings(["x"], kind="other")
    assert embeddings.get_embeddings([None]) == [[1.0, 2.0]]
    assert seen["texts"] == ["passage:  "]
    assert seen["kwargs"]["convert_to_numpy"] is True
    assert seen["kwargs"]["normalize_embeddings"] is False
    assert seen["kwargs"]["show_progress_bar"] is False


def test_query_prefix_and_bad_provider_does_not_call_model(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 2)
    seen = []

    class Model:
        def encode(self, texts, **kwargs):
            seen.extend(texts)
            return [[3, 4] for _ in texts]

    monkeypatch.setattr(embeddings, "_local_embedding_model", lambda: Model())
    assert embeddings.get_embeddings([" ask "], kind="query") == [[3.0, 4.0]]
    assert seen == ["query: ask"]

    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "unknown")
    with pytest.raises(ValueError, match="inconnu"):
        embeddings.get_embeddings(["ask"])


def test_gemini_missing_key_and_response_count_validation(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        embeddings.get_embeddings(["query"])

    monkeypatch.setattr(config, "GEMINI_API_KEY", "offline-test-key")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 2)

    class Client:
        def get_embeddings(self, texts, **kwargs):
            return [[1, 2]]

    monkeypatch.setattr("src.llm.gemini_client.GeminiClient", Client)
    with pytest.raises(ValueError, match="Nombre d'embeddings incohérent"):
        embeddings.get_embeddings(["one", "two"])


def test_local_model_import_error_is_explained_and_not_cached(monkeypatch):
    embeddings._local_embedding_model.cache_clear()
    original_import = builtins.__import__

    def missing_sentence_transformers(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("dependency deliberately unavailable in test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_sentence_transformers)
    try:
        with pytest.raises(ImportError, match="sentence-transformers"):
            embeddings._local_embedding_model()
    finally:
        embeddings._local_embedding_model.cache_clear()
