"""Tests hors ligne du RAG structuré : API simple + chemins Pydantic AI, sans réseau."""
import logging
import sys
import types
from types import SimpleNamespace

import pytest
from src.llm import structured_rag as r
from src.models import RAGAnswer


@pytest.fixture(autouse=True)
def clean_module_cache():
    r._agent = None
    r._agent_model_key = None
    r._logfire_instrumented = False
    yield
    r._agent = None
    r._agent_model_key = None
    r._logfire_instrumented = False


def _fake_pydantic_ai(monkeypatch, agent):
    module = types.ModuleType("pydantic_ai")
    module.Agent = agent
    monkeypatch.setitem(sys.modules, "pydantic_ai", module)
    return module


# --- API simple ---

def test_source_validation_and_defaults(caplog):
    chunks = r._source_chunks([{"text": "source ok", "source": "a"}, {"text": ""}])
    assert len(chunks) == 1 and chunks[0].chunk_index == 0
    assert "ignorée" in caplog.text


def test_structured_answer_grounding_and_abstention():
    class Client:
        def generate_content(self, message, system_prompt=None):
            assert "Question : q" in message
            assert system_prompt
            return "Réponse fondée"

    source = [{"text": "texte vérifiable", "source": "doc"}]
    answer = r.generate_structured_answer("q", "context", source, Client())
    assert answer.grounded and not answer.abstained
    assert answer.sources[0].source == "doc"

    abstain = r.generate_structured_answer("q", "", source, Client())
    assert not abstain.grounded and abstain.abstained and not abstain.sources
    assert "suffisamment" in abstain.answer


def test_blank_generation_fallback():
    class Empty:
        def generate_content(self, *args, **kwargs): return "  "

    answer = r.generate_structured_answer("q", "contexte", [{"text": "preuve"}], Empty())
    assert "suffisamment" in answer.answer
    assert answer.grounded and len(answer.sources) == 1


def test_new_retrieval_arguments_and_explicit_context():
    class Store:
        def search(self, query, *, top_k, min_score):
            assert (query, top_k, min_score) == ("question", 3, 0.25)
            return [{"text": "fait", "source": "doc"}]

    class EchoClient:
        def generate_content(self, message, **kwargs):
            assert "Contexte :\ntexte fourni" in message
            return " ok "

    result = r.generate_structured_answer(
        "question", "  texte fourni  ", client=EchoClient(),
        vector_store=Store(), top_k=3, min_score=0.25,
    )
    assert result.answer == "ok" and result.grounded and result.sources[0].source == "doc"


# --- Couverture ciblée ---

def test_sources_validation_render_and_result_compatibility(caplog):
    chunks = r._source_chunks([
        {"text": "evidence", "source": "doc", "score": .75},
        {"text": ""}, "invalid",
    ])
    assert len(chunks) == 1 and chunks[0].chunk_index == 0
    assert chunks[0].text == "evidence"
    assert "Source RAG 1 ignorée" in caplog.text
    assert "Source RAG 2 ignorée" in caplog.text
    assert "similarité=0.7500" in r._render_context(chunks)
    fallback = r._source_chunks([{"text": "text", "metadata": {"source": "fallback"}}])
    assert r._render_context(fallback).startswith("[1] fallback\ntext")
    assert r._render_context(r._source_chunks([{"text": "no label"}])).startswith("[1] source 1")
    assert r._source_chunks(None) == []

    class Client:
        def generate_content(self, *args, **kwargs): return "réponse"

    filtered_answer = r.generate_structured_answer(
        "q", sources=[{"text": "preuve", "source": "ok"}, {"text": ""}], client=Client(),
    )
    assert filtered_answer.answer == "réponse"
    assert [source.source for source in filtered_answer.sources] == ["ok"]

    valid = RAGAnswer(answer="a", sources=[{"text": "e"}], grounded=True)
    assert r._result_output(SimpleNamespace(output=valid)) is valid
    assert r._result_output(SimpleNamespace(output=None, data={
        "answer": "b", "sources": [], "grounded": False,
    })).answer == "b"
    assert r._result_output({"answer": "c", "sources": [], "grounded": False}).answer == "c"
    assert r._result_output({"answer": "", "sources": [], "grounded": False}).answer == ""


def test_abstains_without_valid_sources_or_context(monkeypatch):
    class Store:
        def search(self, *args, **kwargs):
            assert args == ("q",) and kwargs == {"top_k": None, "min_score": None}
            return []

    monkeypatch.setattr(r, "VectorStoreManager", lambda: Store())
    monkeypatch.setattr(r, "_get_agent", lambda: pytest.fail("aucun appel LLM attendu"))
    empty = r.generate_structured_answer("q")
    assert empty.abstained and not empty.grounded and empty.sources == []
    assert "suffisamment" in empty.answer
    blank = r.generate_structured_answer("q", context="  ", sources=[{"text": "source"}])
    assert blank.abstained and blank.sources == []
    invalid = r.generate_structured_answer("q", sources=[{"text": ""}], client=object())
    assert invalid.abstained


def test_vector_store_parameters_and_legacy_client():
    class Store:
        def search(self, query, **kwargs):
            assert query == "question" and kwargs == {"top_k": 3, "min_score": .2}
            return [{"text": "fait", "source": "source"}]

    class Client:
        def generate_content(self, message, **kwargs):
            assert "Question : question" in message and "fait" in message
            assert kwargs == {"system_prompt": r.SYSTEM_PROMPT}
            return "  answer  "

    result = r.generate_structured_answer(
        "question", client=Client(), vector_store=Store(), top_k=3, min_score=.2,
    )
    assert result.answer == "answer" and result.grounded and not result.abstained
    assert len(result.sources) == 1 and result.sources[0].source == "source"
    assert result.sources[0].text == "fait"

    class EmptyClient:
        def generate_content(self, *args, **kwargs): return ""

    empty = r.generate_structured_answer("q", sources=[{"text": "fact"}], client=EmptyClient())
    assert empty.answer == r.ABSTENTION_MESSAGE and empty.grounded and empty.sources


def test_agent_result_is_validated_and_retrieved_sources_are_authoritative(monkeypatch):
    class Agent:
        def run_sync(self, request):
            assert request.startswith(
                "Question : q\n\nContexte documentaire :\n"
                "[1] source 1 (similarité=0.4000)\névidence"
            )
            return SimpleNamespace(output={
                "answer": " typed ", "sources": [], "grounded": True, "confidence": .8,
            })

    monkeypatch.setattr(r, "_get_agent", lambda: Agent())
    answer = r.generate_structured_answer("q", sources=[{"text": "évidence", "score": .4}])
    assert answer.answer == "typed" and answer.grounded and not answer.abstained
    assert answer.sources[0].text == "évidence"
    assert answer.confidence == .8


def test_agent_blank_answer_fallback_and_model_error_propagates(monkeypatch):
    class Agent:
        def run_sync(self, request):
            return SimpleNamespace(output=RAGAnswer.model_construct(
                answer="   ", sources=[], grounded=True, abstained=False, confidence=None,
            ))

    monkeypatch.setattr(r, "_get_agent", lambda: Agent())
    answer = r.generate_structured_answer("q", sources=[{"text": "preuve"}])
    assert answer.answer == r.ABSTENTION_MESSAGE and "suffisamment" in answer.answer
    assert answer.grounded and len(answer.sources) == 1

    class FailingAgent:
        def run_sync(self, request): raise RuntimeError("LLM offline")

    monkeypatch.setattr(r, "_get_agent", lambda: FailingAgent())
    with pytest.raises(RuntimeError, match="LLM offline"):
        r.generate_structured_answer("q", sources=[{"text": "preuve"}])


def test_instrumentation_success_idempotence_and_optional_failure(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=r.__name__)
    calls = []
    monkeypatch.setattr(r, "configure_observability", lambda: calls.append("configure"))
    fake_logfire = types.ModuleType("logfire")
    fake_logfire.instrument_pydantic_ai = lambda: calls.append("instrument")
    monkeypatch.setitem(sys.modules, "logfire", fake_logfire)
    r._instrument_pydantic_ai()
    r._instrument_pydantic_ai()
    assert calls == ["configure", "instrument"] and r._logfire_instrumented

    r._logfire_instrumented = False

    def unavailable(): raise RuntimeError("optional observability unavailable")

    monkeypatch.setattr(r, "configure_observability", unavailable)
    r._instrument_pydantic_ai()
    assert not r._logfire_instrumented
    assert "indisponible" in caplog.text


def test_agent_missing_dependency_and_missing_api_key(monkeypatch):
    monkeypatch.setitem(sys.modules, "pydantic_ai", None)
    with pytest.raises(ImportError, match="Installez pydantic-ai"): r._get_agent()

    _fake_pydantic_ai(monkeypatch, lambda *args, **kwargs: object())
    monkeypatch.setattr(r.config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(r.config, "GOOGLE_API_KEY", "")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"): r._get_agent()


def test_get_agent_output_type_model_prefix_key_and_cache(monkeypatch):
    calls = []

    class Agent:
        def __init__(self, model, output_type=None, system_prompt=None, **kwargs):
            calls.append((model, {"output_type": output_type, "system_prompt": system_prompt, **kwargs}))

    _fake_pydantic_ai(monkeypatch, Agent)
    monkeypatch.setattr(r, "_instrument_pydantic_ai", lambda: None)
    monkeypatch.setattr(r.config, "GEMINI_MODEL", "vendor:model")
    monkeypatch.setattr(r.config, "GEMINI_API_KEY", "primary-key")
    monkeypatch.setattr(r.config, "GOOGLE_API_KEY", "secondary-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    agent = r._get_agent()
    assert calls == [("vendor:model", {
        "output_type": r._GeneratedAnswer,
        "system_prompt": r.SYSTEM_PROMPT,
        "retries": 2,
    })]
    assert r._agent_model_key == ("vendor:model", "primary-key")
    assert r._get_agent() is agent and len(calls) == 1
    assert __import__("os").environ["GOOGLE_API_KEY"] == "primary-key"


def test_get_agent_result_type_and_generation_model_fallback(monkeypatch):
    calls = []

    def Agent(model, result_type=None, system_prompt=None, **kwargs):
        calls.append((model, {"result_type": result_type, "system_prompt": system_prompt, **kwargs}))
        return object()

    _fake_pydantic_ai(monkeypatch, Agent)
    monkeypatch.setattr(r, "_instrument_pydantic_ai", lambda: None)
    monkeypatch.delattr(r.config, "GEMINI_MODEL")
    monkeypatch.setattr(r.config, "GENERATION_MODEL", "gemini-fallback")
    monkeypatch.setattr(r.config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(r.config, "GOOGLE_API_KEY", "alias-key")

    r._get_agent()
    assert calls == [("google:gemini-fallback", {
        "result_type": r._GeneratedAnswer,
        "system_prompt": r.SYSTEM_PROMPT,
        "retries": 2,
    })]


def test_get_agent_signature_failure_and_constructor_keyword_fallback(monkeypatch):
    calls = []

    def Agent(model, **kwargs):
        calls.append((model, kwargs.copy()))
        if "result_type" in kwargs:
            raise TypeError("wrapper only accepts output_type")
        return "agent"

    _fake_pydantic_ai(monkeypatch, Agent)
    monkeypatch.setattr(r, "_instrument_pydantic_ai", lambda: None)
    monkeypatch.setattr(r.config, "GEMINI_MODEL", "gemini-signature-failure")
    monkeypatch.setattr(r.config, "GEMINI_API_KEY", "primary-key")

    def signature_unavailable(_agent): raise ValueError("signature unavailable")

    monkeypatch.setattr(r.inspect, "signature", signature_unavailable)
    assert r._get_agent() == "agent"
    common = {"system_prompt": r.SYSTEM_PROMPT, "retries": 2}
    assert calls == [
        ("google:gemini-signature-failure", {"result_type": r._GeneratedAnswer, **common}),
        ("google:gemini-signature-failure", {"output_type": r._GeneratedAnswer, **common}),
    ]


def test_get_agent_signature_typeerror(monkeypatch):
    calls = []

    class Agent:
        def __init__(self, model, result_type=None, system_prompt=None, **kwargs):
            calls.append((model, {"result_type": result_type, "system_prompt": system_prompt, **kwargs}))

    _fake_pydantic_ai(monkeypatch, Agent)
    monkeypatch.setattr(r, "_instrument_pydantic_ai", lambda: None)
    monkeypatch.setattr(r.config, "GEMINI_MODEL", "gemini-signature-typeerror")
    monkeypatch.setattr(r.config, "GEMINI_API_KEY", "primary-key")

    def bad_signature(_agent): raise TypeError("not introspectable")

    monkeypatch.setattr(r.inspect, "signature", bad_signature)
    r._get_agent()
    assert calls == [("google:gemini-signature-typeerror", {
        "result_type": r._GeneratedAnswer,
        "system_prompt": r.SYSTEM_PROMPT,
        "retries": 2,
    })]