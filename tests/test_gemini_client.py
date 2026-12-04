"""Tests hors ligne du client Gemini : helpers, backends, rate limiter, adaptateurs."""
import asyncio
from datetime import timedelta
from types import SimpleNamespace

import pytest
from src import config
from src.llm import gemini_client as g


def bare(backend="google-genai"):
    client = object.__new__(g.GeminiClient)
    client._backend = backend
    client.model_name = "fake-model"
    client.embedding_model_name = "fake-embedding"
    return client


# --- Helpers et constructeur ---

def test_helpers_and_constructor(monkeypatch):
    assert g._sanitize_text(None) == "" and g._sanitize_text(" x ") == "x"
    assert g._normalize_task_type("retrieval-doc") == "RETRIEVAL_DOCUMENT"
    assert g._normalize_task_type("new-type") == "NEW-TYPE"
    assert g._extract_embedding_vector([1, 2]) == [1., 2.]
    with pytest.raises(TypeError): g._extract_embedding_vector(object())
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    with pytest.raises(ValueError): g.GeminiClient()


def test_text_task_and_embedding_shape_helpers():
    assert g._sanitize_text(None) == ""
    assert g._sanitize_text(42) == "42"
    assert g._sanitize_text("  x  ") == "x"
    assert g._normalize_task_type(None) is None
    assert g._normalize_task_type(" retrieval-doc ") == "RETRIEVAL_DOCUMENT"
    assert g._normalize_task_type("new-task") == "NEW-TASK"
    assert g._extract_embedding_vector(SimpleNamespace(values=[1, "2"])) == [1.0, 2.0]
    assert g._extract_embedding_vector(SimpleNamespace(values=[3])) == [3.0]
    with pytest.raises(TypeError): g._extract_embedding_vector(object())


# --- Backend google-genai ---

def test_google_generation_stream_and_embeddings(monkeypatch):
    c = bare(); calls = {}

    class Models:
        def generate_content(self, **kw): calls['gen'] = kw; return SimpleNamespace(text='answer')

        def generate_content_stream(self, **kw):
            return [SimpleNamespace(text='one'), SimpleNamespace(text=None), SimpleNamespace(text='two')]

        def embed_content(self, **kw):
            calls.setdefault('emb', []).append(kw)
            return SimpleNamespace(embeddings=[[1, 2] for _ in kw['contents']])

    c._client = SimpleNamespace(models=Models())
    assert c.generate_content('p', 'system', .5) == 'answer'
    assert calls['gen']['config'] == {'temperature': .5, 'system_instruction': 'system'}
    assert list(c.stream_content('p')) == ['one', 'two']
    assert c.get_embeddings(['a', 'b', 'c'], batch_size=2, task_type='retrieval-query') == [[1., 2.]] * 3
    assert len(calls['emb']) == 2 and calls['emb'][0]['config'].task_type == 'RETRIEVAL_QUERY'


def test_google_empty_and_single_embedding(monkeypatch):
    c = bare()
    c._client = SimpleNamespace(models=SimpleNamespace(embed_content=lambda **kw: SimpleNamespace(embeddings=[])))
    assert c.get_embeddings([]) == []
    c._client.models.embed_content = lambda **kw: SimpleNamespace(embeddings=[[3]])
    assert c.get_embedding('x') == [3.]


def test_google_generation_stream_batch_embeddings_and_empty():
    calls = []

    class Models:
        def generate_content(self, **kw): calls.append(("generate", kw)); return SimpleNamespace(text=None)

        def generate_content_stream(self, **kw):
            calls.append(("stream", kw))
            return [SimpleNamespace(text="a"), SimpleNamespace(text=""), SimpleNamespace(text="b")]

        def embed_content(self, **kw):
            calls.append(("embed", kw))
            return SimpleNamespace(embeddings=[[1, 2] for _ in kw["contents"]])

    client = bare(); client._client = SimpleNamespace(models=Models())
    assert client.generate_content("p", temperature=0.7) == ""
    assert calls[0][1]["config"] == {"temperature": 0.7}
    assert list(client.stream_content("p", "sys")) == ["a", "b"]
    assert calls[1][1]["config"]["system_instruction"] == "sys"
    assert client.get_embeddings([" a ", "", "c"], batch_size=2,
                                 task_type="retrieval-query", output_dimensionality=8) == [[1., 2.]] * 3
    batches = [item[1] for item in calls if item[0] == "embed"]
    assert [len(batch["contents"]) for batch in batches] == [2, 1]
    assert batches[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert batches[0]["config"].output_dimensionality == 8
    assert client.get_embeddings([]) == []
    assert client.get_embedding("  ") == [1., 2.]


# --- Backend legacy google-generativeai ---

def test_legacy_backend(monkeypatch):
    c = bare('google-generativeai')

    class Model:
        def __init__(self, *a, **kw): pass

        def generate_content(self, *a, **kw):
            if kw.get('stream'): return [SimpleNamespace(text='legacy-stream')]
            return SimpleNamespace(text='legacy')

    c._client = SimpleNamespace(GenerativeModel=Model, embed_content=lambda **kw: {'embedding': [[1, 2], [3, 4]]})
    assert c.generate_content('x') == 'legacy'
    assert list(c.stream_content('x')) == ['legacy-stream']
    assert c.get_embeddings(['a', 'b'], task_type='retrieval_doc') == [[1., 2.], [3., 4.]]


def test_legacy_backend_content_stream_and_embedding_variants():
    seen = []

    class Model:
        def __init__(self, name, **kwargs): seen.append((name, kwargs))

        def generate_content(self, prompt, **kwargs):
            if kwargs.get("stream"): return [SimpleNamespace(text="part")]
            return SimpleNamespace(text="legacy")

    client = bare("google-generativeai")
    client._client = SimpleNamespace(
        GenerativeModel=Model,
        embed_content=lambda **kw: {"embedding": [1, 2]},
    )
    assert client.generate_content("question", "instruction") == "legacy"
    assert list(client.stream_content("q")) == ["part"]
    assert client.get_embeddings(["one"], task_type="classification", output_dimensionality=3) == [[1, 2]]
    assert seen[0][0] == "fake-model" and seen[0][1]["system_instruction"] == "instruction"
    assert client.get_embeddings(["one", "two"], batch_size=1) == [[1, 2], [1, 2]]


# --- Rate limiter / retries ---

def test_rate_limiter_async_and_quota_delay_parsing(monkeypatch):
    now = [0.0]; sleeps = []
    monkeypatch.setattr(g.time, "monotonic", lambda: now[0])

    def sleep(delay): sleeps.append(delay); now[0] += delay

    monkeypatch.setattr(g.time, "sleep", sleep)
    limiter = g._JudgeRateLimiter(2)
    limiter.acquire(); limiter.acquire(); limiter.acquire()
    assert sleeps[-1] == pytest.approx(30)
    assert g._JudgeRateLimiter(0).rpm == 1
    assert g._retry_delay_seconds(RuntimeError('429 {"retryDelay":"4.5s"}'), 0) == 4.5
    assert g._retry_delay_seconds(RuntimeError("ordinary"), 2) is None
    assert g._retry_delay_seconds(RuntimeError("RESOURCE_EXHAUSTED"), 3) == 8
    assert g._retry_delay_seconds(RuntimeError("429"), 1) == 2
    assert g._retry_delay_seconds(type("E", (Exception,), {"code": 429, "retry_delay": timedelta(seconds=6)})(), 0) == 6

    async def check():
        await limiter.acquire_async()

    asyncio.run(check())


def test_sync_judge_retries_only_quota(monkeypatch):
    sleeps = []; attempts = [0]
    monkeypatch.setenv("RAG_JUDGE_MAX_RETRIES", "1")
    monkeypatch.setattr(g, "_judge_limiter", lambda: SimpleNamespace(acquire=lambda: None))
    monkeypatch.setattr(g.time, "sleep", sleeps.append)

    def operation():
        attempts[0] += 1
        if attempts[0] == 1: raise RuntimeError("429 retry in 2s")
        return "ok"

    assert g._judge_call_sync(operation) == "ok"
    assert sleeps == [2]
    with pytest.raises(RuntimeError, match="nonquota"):
        g._judge_call_sync(lambda: (_ for _ in ()).throw(RuntimeError("nonquota")))


def test_async_judge_retries_and_exhaustion(monkeypatch):
    sleeps = []; attempts = [0]
    monkeypatch.setenv("RAG_JUDGE_MAX_RETRIES", "1")

    async def no_wait(): return None

    monkeypatch.setattr(g, "_judge_limiter", lambda: SimpleNamespace(acquire_async=no_wait))

    async def fake_sleep(delay): sleeps.append(delay)

    monkeypatch.setattr(g.asyncio, "sleep", fake_sleep)

    async def run():
        async def retry():
            attempts[0] += 1
            if attempts[0] == 1: raise RuntimeError("429 retry delay 1s")
            return "async-ok"

        assert await g._judge_call_async(retry) == "async-ok"
        assert attempts[0] == 2
        monkeypatch.setenv("RAG_JUDGE_MAX_RETRIES", "1")
        exhausted = [0]

        async def quota_exhausted():
            exhausted[0] += 1
            raise RuntimeError("429")

        with pytest.raises(RuntimeError, match="429"):
            await g._judge_call_async(quota_exhausted)
        assert exhausted[0] == 2
        monkeypatch.setenv("RAG_JUDGE_MAX_RETRIES", "0")

        async def fail(): raise ValueError("bad")

        with pytest.raises(ValueError): await g._judge_call_async(fail)

    asyncio.run(run())
    assert sleeps == [1.0, 1.0]


# --- Fabriques et adaptateur LangChain ---

def test_create_llm_requires_api_key(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)

    import sys, types
    m = types.ModuleType('langchain_google_genai'); m.ChatGoogleGenerativeAI = lambda **kw: kw
    monkeypatch.setitem(sys.modules, 'langchain_google_genai', m)
    with pytest.raises(ValueError): g.create_llm_client()


def test_factory_and_missing_credentials(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    with pytest.raises(ValueError): g.GeminiClient()
    with pytest.raises(ValueError): g.get_genai_client.__wrapped__()
    monkeypatch.setattr(g, "GeminiClient", lambda **kw: kw)
    assert g.create_gemini_client("chosen") == {"model_name": "chosen"}


def test_async_judge_adapter_contents_sync_async_and_text_validation(monkeypatch):
    import sys
    import types
    monkeypatch.setattr(config, "GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    monkeypatch.setattr(config, "GEMINI_MODEL", "model-id")

    class Message:
        def __init__(self, content, kind="human"):
            self.content = content; self.type = kind

    class AIMessage(Message):
        pass

    class BaseChatModel:
        def __init__(self, **kwargs): self.__dict__.update(kwargs)

    class Part:
        @staticmethod
        def from_text(text): return {"text": text}

    class Content:
        def __init__(self, **kwargs): self.__dict__.update(kwargs)

    class Response:
        text = "answer"

    class Models:
        def generate_content(self, **kwargs): self.kwargs = kwargs; return Response()

    class AsyncModels:
        async def generate_content(self, **kwargs): return Response()

    models = Models()
    fake_client = SimpleNamespace(models=models, aio=SimpleNamespace(models=AsyncModels()))
    google = types.ModuleType("google"); google.__path__ = []
    genai = types.ModuleType("google.genai"); genai.__path__ = []
    genai.types = SimpleNamespace(Content=Content, Part=Part)
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    core = types.ModuleType("langchain_core"); core.__path__ = []
    language = types.ModuleType("langchain_core.language_models"); language.__path__ = []
    chat = types.ModuleType("langchain_core.language_models.chat_models"); chat.BaseChatModel = BaseChatModel
    messages = types.ModuleType("langchain_core.messages"); messages.AIMessage = AIMessage; messages.BaseMessage = Message
    outputs = types.ModuleType("langchain_core.outputs")

    class ChatGeneration:
        def __init__(self, **kwargs): self.__dict__.update(kwargs)

    class ChatResult:
        def __init__(self, **kwargs): self.__dict__.update(kwargs)

    outputs.ChatGeneration = ChatGeneration; outputs.ChatResult = ChatResult
    monkeypatch.setitem(sys.modules, "langchain_core", core)
    monkeypatch.setitem(sys.modules, "langchain_core.language_models", language)
    monkeypatch.setitem(sys.modules, "langchain_core.language_models.chat_models", chat)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", messages)
    monkeypatch.setitem(sys.modules, "langchain_core.outputs", outputs)
    monkeypatch.setattr(sys.modules["pydantic"], "PrivateAttr", lambda **kwargs: None)
    monkeypatch.setattr(g, "_judge_limiter", lambda: SimpleNamespace(
        acquire=lambda: None, acquire_async=lambda: asyncio.sleep(0)
    ))
    monkeypatch.setattr(g, "get_genai_client", lambda: fake_client)
    judge = g.create_llm_client(temperature=.4, model_name="judge-model")
    messages_in = [Message("system", "system"), Message("question"), Message([{"text": "multi"}, "part"]), Message("")]
    system, content = judge._contents(messages_in)
    assert system == "system" and [item.role for item in content] == ["user", "user"]
    result = judge._generate(messages_in)
    assert result.generations[0].message.content == "answer"
    assert models.kwargs["config"]["system_instruction"] == "system"
    assert asyncio.run(judge._agenerate(messages_in)).generations[0].message.content == "answer"
    with pytest.raises(ValueError, match="aucun texte"):
        judge._text(SimpleNamespace(text=None))
    assert judge._identifying_params == {"model_name": "judge-model", "temperature": .4}