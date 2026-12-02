"""Tests hors ligne de l'adaptateur async du juge défini dans gemini_client.py."""
from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

from src import config
from src.llm import gemini_client as g


class FakeBaseChatModel:
    """Minimum de BaseChatModel requis pour exercer le code applicatif."""
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeMessage:
    def __init__(self, content, kind="human"):
        self.content = content
        self.type = kind


class FakeAIMessage(FakeMessage):
    def __init__(self, content):
        super().__init__(content, "ai")


def install_judge_imports(monkeypatch):
    """Installe des stubs d'import minimaux, sans SDK ni accès réseau."""
    lc = types.ModuleType("langchain_core")
    lc.__path__ = []
    lm = types.ModuleType("langchain_core.language_models")
    lm.__path__ = []
    chat_models = types.ModuleType("langchain_core.language_models.chat_models")
    chat_models.BaseChatModel = FakeBaseChatModel
    messages = types.ModuleType("langchain_core.messages")
    messages.AIMessage = FakeAIMessage
    messages.BaseMessage = FakeMessage
    outputs = types.ModuleType("langchain_core.outputs")
    outputs.ChatGeneration = lambda **kw: SimpleNamespace(**kw)
    outputs.ChatResult = lambda **kw: SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "langchain_core", lc)
    monkeypatch.setitem(sys.modules, "langchain_core.language_models", lm)
    monkeypatch.setitem(sys.modules, "langchain_core.language_models.chat_models", chat_models)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", messages)
    monkeypatch.setitem(sys.modules, "langchain_core.outputs", outputs)

    class Part:
        @staticmethod
        def from_text(*, text):
            return {"text": text}

    class Content:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    google = sys.modules.get("google") or types.ModuleType("google")
    google.__path__ = getattr(google, "__path__", [])
    genai = types.ModuleType("google.genai")
    genai.__path__ = []
    genai.types = SimpleNamespace(Content=Content, Part=Part)
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    google.genai = genai
    return genai


def make_client(response=None, *, raises=None):
    seen = []

    async def generate_content(**kwargs):
        seen.append(kwargs)
        if raises:
            raise raises
        return response

    # Interface du transport asynchrone google-genai, simulée localement.
    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
        models=SimpleNamespace(generate_content=lambda **kw: response),
    )
    return client, seen


def build_model(monkeypatch, *, response=None, raises=None, model_name=None, temperature=0.4):
    install_judge_imports(monkeypatch)
    client, seen = make_client(response, raises=raises)

    class NoWaitLimiter:
        def acquire(self):
            pass

        async def acquire_async(self):
            pass

    monkeypatch.setattr(g, "_judge_limiter", lambda: NoWaitLimiter())
    monkeypatch.setattr(g, "get_genai_client", lambda: client)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "unit-test-key")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    monkeypatch.setattr(config, "GEMINI_JUDGE_MODEL", "judge-config")
    monkeypatch.setattr(config, "GEMINI_MODEL", "generation-config")
    return g.create_llm_client(temperature=temperature, model_name=model_name), client, seen


def test_missing_api_key_fails_before_import(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        g.create_llm_client()


def test_missing_dependency_has_actionable_import_error(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    real_import = __import__

    def missing_judge_dependency(name, globals=None, locals=None, fromlist=(), level=0):
        # Bloque explicitement les imports exécutés par create_llm_client,
        # même si le module cible est déjà présent dans sys.modules.
        if name.startswith("langchain_core") or (
            name == "google" and "genai" in fromlist
        ):
            raise ImportError("not installed")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", missing_judge_dependency)
    with pytest.raises(
        ImportError,
        match="Le juge RAGAS nécessite langchain-core et google-genai",
    ):
        g.create_llm_client()


def test_configured_model_and_temperature_are_used(monkeypatch):
    model, _, _ = build_model(monkeypatch)
    assert model.model_name == "judge-config"
    assert model.temperature == pytest.approx(0.4)
    assert model._llm_type == "sportsee-google-genai-async"
    assert model._identifying_params == {"model_name": "judge-config", "temperature": 0.4}


def test_explicit_model_and_temperature_override_configuration(monkeypatch):
    model, _, _ = build_model(monkeypatch, model_name="explicit", temperature=0.75)
    assert model.model_name == "explicit"
    assert model.temperature == pytest.approx(0.75)


def test_generation_model_is_fallback_when_judge_model_missing(monkeypatch):
    install_judge_imports(monkeypatch)
    client, _ = make_client(SimpleNamespace(text="ok"))
    monkeypatch.setattr(g, "get_genai_client", lambda: client)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "key")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    monkeypatch.setattr(config, "GEMINI_JUDGE_MODEL", None)
    monkeypatch.setattr(config, "GEMINI_MODEL", "fallback-model")
    assert g.create_llm_client().model_name == "fallback-model"


def test_client_factory_fallback_creates_client_when_cached_factory_fails(monkeypatch):
    genai = install_judge_imports(monkeypatch)
    calls = []
    genai.Client = lambda **kw: calls.append(kw) or make_client(SimpleNamespace(text="ok"))[0]
    genai.types.HttpOptions = lambda **kw: kw
    monkeypatch.setattr(config, "GEMINI_API_KEY", "fallback-key")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    monkeypatch.setattr(config, "DISABLE_SSL_VERIFY", False)
    monkeypatch.setattr(g, "get_genai_client", lambda: (_ for _ in ()).throw(RuntimeError("factory")))
    model = g.create_llm_client()
    assert model._client is not None
    assert calls == [{"api_key": "fallback-key", "http_options": None}]


def test_contents_separate_system_and_user_messages(monkeypatch):
    model, _, seen = build_model(monkeypatch, response=SimpleNamespace(text="answer"))
    result = asyncio.run(model._agenerate([
        FakeMessage("system one", "system"),
        FakeMessage("user question"),
        FakeMessage("system two", "system"),
        FakeMessage("assistant context", "ai"),
    ]))
    call = seen[0]
    assert call["config"] == {"temperature": 0.4, "system_instruction": "system one\n\nsystem two"}
    assert [(entry.role, entry.parts) for entry in call["contents"]] == [
        ("user", [{"text": "user question"}]),
        ("model", [{"text": "assistant context"}]),
    ]
    assert result.generations[0].message.content == "answer"


def test_contents_skip_empty_and_flatten_multimodal_parts(monkeypatch):
    model, _, seen = build_model(monkeypatch, response=SimpleNamespace(text="ok"))
    messages = [FakeMessage(""), FakeMessage([{"text": "alpha"}, {"text": "beta"}])]
    result = asyncio.run(model._agenerate(messages))
    assert "system_instruction" not in seen[0]["config"]
    assert len(seen[0]["contents"]) == 1
    assert seen[0]["contents"][0].parts == [{"text": "alpha beta"}]
    assert result.generations[0].message.content == "ok"


def test_async_call_uses_async_transport_and_expected_arguments(monkeypatch):
    model, _, seen = build_model(monkeypatch, response=SimpleNamespace(text="async answer"))
    result = asyncio.run(model._agenerate([FakeMessage("question")]))
    assert len(seen) == 1
    assert seen[0]["model"] == "judge-config"
    assert seen[0]["config"] == {"temperature": 0.4}
    assert result.generations[0].message.content == "async answer"


def test_json_result_text_is_preserved_for_complete_json(monkeypatch):
    text = '{"verdict": "pass", "score": 1.0}'
    model, _, _ = build_model(monkeypatch, response=SimpleNamespace(text=text))
    result = asyncio.run(model._agenerate([FakeMessage("judge this")]))
    assert result.generations[0].message.content == text


def test_partial_json_result_text_is_preserved(monkeypatch):
    text = '{"verdict": "pass", "score":'
    model, _, _ = build_model(monkeypatch, response=SimpleNamespace(text=text))
    result = asyncio.run(model._agenerate([FakeMessage("judge this")]))
    assert result.generations[0].message.content == text


def test_response_without_text_raises_clear_error(monkeypatch):
    model, _, _ = build_model(monkeypatch, response=SimpleNamespace(text=None))
    with pytest.raises(ValueError, match="aucun texte au juge RAGAS"):
        asyncio.run(model._agenerate([FakeMessage("question")]))


def test_response_missing_text_attribute_raises_clear_error(monkeypatch):
    model, _, _ = build_model(monkeypatch, response=SimpleNamespace())
    with pytest.raises(ValueError, match="aucun texte au juge RAGAS"):
        asyncio.run(model._agenerate([FakeMessage("question")]))


def test_async_transport_exception_propagates_without_network(monkeypatch):
    failure = RuntimeError("simulated transport failure")
    model, _, seen = build_model(monkeypatch, raises=failure)
    with pytest.raises(RuntimeError, match="simulated transport failure"):
        asyncio.run(model._agenerate([FakeMessage("question")]))
    assert len(seen) == 1


def test_non_string_response_text_is_converted_to_string(monkeypatch):
    model, _, _ = build_model(monkeypatch, response=SimpleNamespace(text=123))
    result = asyncio.run(model._agenerate([FakeMessage("question")]))
    assert result.generations[0].message.content == "123"


def test_sync_generate_path_still_constructs_chat_result(monkeypatch):
    model, client, _ = build_model(monkeypatch, response=SimpleNamespace(text="sync"))
    sync_calls = []
    client.models.generate_content = lambda **kw: sync_calls.append(kw) or SimpleNamespace(text="sync")
    result = model._generate([FakeMessage("question")])
    assert sync_calls[0]["model"] == "judge-config"
    assert result.generations[0].message.content == "sync"
