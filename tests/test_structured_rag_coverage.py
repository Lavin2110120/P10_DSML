"""Tests des chemins de validation et d'abstention de structured_rag."""
from types import SimpleNamespace

import pytest
from src.llm import structured_rag as r
from src.models import RAGAnswer


def test_sources_validation_render_and_result_compatibility(caplog):
    chunks = r._source_chunks([
        {"text": "evidence", "source": "doc", "score": .75},
        {"text": ""},
        "invalid",
    ])
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert "ignorée" in caplog.text
    assert "similarité=0.7500" in r._render_context(chunks)
    assert r._render_context(r._source_chunks([{"text": "text", "metadata": {"source": "fallback"}}])).startswith("[1] fallback")
    assert r._source_chunks(None) == []
    valid_sources = [{"text": "evidence", "source": "doc"}]
    assert r._result_output(SimpleNamespace(output=RAGAnswer(answer="a", sources=valid_sources, grounded=True))).answer == "a"
    assert r._result_output(SimpleNamespace(output=None, data={"answer": "b", "sources": [], "grounded": False})).answer == "b"
    assert r._result_output({"answer": "c", "sources": [], "grounded": False}).answer == "c"


def test_abstains_without_valid_sources_or_context(monkeypatch):
    class Store:
        def search(self, *args, **kwargs): return []
    monkeypatch.setattr(r, "VectorStoreManager", lambda: Store())
    answer = r.generate_structured_answer("q")
    assert answer.abstained and not answer.grounded and answer.sources == []
    answer = r.generate_structured_answer("q", context="  ", sources=[{"text": "source"}])
    assert answer.abstained
    # Invalid source records are removed before deciding whether model invocation is permitted.
    answer = r.generate_structured_answer("q", sources=[{"text": ""}], client=object())
    assert answer.abstained


def test_legacy_client_and_vector_store_arguments():
    class Store:
        def search(self, query, **kwargs):
            assert query == "question" and kwargs == {"top_k": 3, "min_score": .2}
            return [{"text": "fact", "source": "source"}]
    class Client:
        def generate_content(self, prompt, **kwargs):
            assert "Question : question" in prompt and "fact" in prompt
            return "  answer  "
    result = r.generate_structured_answer("question", client=Client(), vector_store=Store(), top_k=3, min_score=.2)
    assert result.answer == "answer" and result.grounded and not result.abstained
    assert result.sources[0].source == "source"
    class EmptyClient:
        def generate_content(self, *args, **kwargs): return ""
    empty = r.generate_structured_answer("q", sources=[{"text": "fact"}], client=EmptyClient())
    assert empty.answer == r.ABSTENTION_MESSAGE and empty.grounded


def test_agent_output_path(monkeypatch):
    class Agent:
        def run_sync(self, request):
            assert "similarité=0.4000" in request
            return SimpleNamespace(output={"answer": "typed", "sources": [{"text": "evidence"}], "grounded": True})
    monkeypatch.setattr(r, "_get_agent", lambda: Agent())
    answer = r.generate_structured_answer("q", sources=[{"text": "evidence", "score": .4}])
    assert answer.answer == "typed" and answer.grounded
