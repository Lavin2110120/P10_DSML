from types import SimpleNamespace
import pytest
from src import config
from src.llm import gemini_client as g

def bare(backend='google-genai'):
    c=object.__new__(g.GeminiClient); c._backend=backend; c.model_name='m'; c.embedding_model_name='e'; return c

def test_helpers_and_constructor(monkeypatch):
    assert g._sanitize_text(None)=='' and g._sanitize_text(' x ')=='x'
    assert g._normalize_task_type('retrieval-doc')=='RETRIEVAL_DOCUMENT'
    assert g._normalize_task_type('new-type')=='NEW-TYPE'
    assert g._extract_embedding_vector([1,2])==[1.,2.]
    with pytest.raises(TypeError): g._extract_embedding_vector(object())
    monkeypatch.setattr(config,'GEMINI_API_KEY',None); monkeypatch.setattr(config,'GOOGLE_API_KEY',None)
    with pytest.raises(ValueError): g.GeminiClient()

def test_google_generation_stream_and_embeddings(monkeypatch):
    c=bare(); calls={}
    class Models:
        def generate_content(self,**kw): calls['gen']=kw; return SimpleNamespace(text='answer')
        def generate_content_stream(self,**kw): return [SimpleNamespace(text='one'),SimpleNamespace(text=None),SimpleNamespace(text='two')]
        def embed_content(self,**kw): calls.setdefault('emb',[]).append(kw); return SimpleNamespace(embeddings=[[1,2] for _ in kw['contents']])
    c._client=SimpleNamespace(models=Models())
    assert c.generate_content('p','system',.5)=='answer'
    assert calls['gen']['config']=={'temperature':.5,'system_instruction':'system'}
    assert list(c.stream_content('p'))==['one','two']
    assert c.get_embeddings(['a','b','c'],batch_size=2,task_type='retrieval-query')==[[1.,2.]]*3
    assert len(calls['emb'])==2 and calls['emb'][0]['config'].task_type=='RETRIEVAL_QUERY'

def test_google_empty_and_single_embedding(monkeypatch):
    c=bare(); c._client=SimpleNamespace(models=SimpleNamespace(embed_content=lambda **kw:SimpleNamespace(embeddings=[])))
    assert c.get_embeddings([])==[]
    c._client.models.embed_content=lambda **kw:SimpleNamespace(embeddings=[[3]])
    assert c.get_embedding('x')==[3.]

def test_legacy_backend(monkeypatch):
    c=bare('google-generativeai')
    class Model:
        def __init__(self,*a,**kw): pass
        def generate_content(self,*a,**kw):
            if kw.get('stream'): return [SimpleNamespace(text='legacy-stream')]
            return SimpleNamespace(text='legacy')
    c._client=SimpleNamespace(GenerativeModel=Model,embed_content=lambda **kw:{'embedding':[[1,2],[3,4]]})
    assert c.generate_content('x')=='legacy'
    assert list(c.stream_content('x'))==['legacy-stream']
    assert c.get_embeddings(['a','b'],task_type='retrieval_doc')==[[1.,2.],[3.,4.]]

def test_create_llm_requires_api_key(monkeypatch):
    monkeypatch.setattr(config,'GEMINI_API_KEY',None); monkeypatch.setattr(config,'GOOGLE_API_KEY',None)
    
    import sys, types
    m=types.ModuleType('langchain_google_genai'); m.ChatGoogleGenerativeAI=lambda **kw:kw
    monkeypatch.setitem(sys.modules,'langchain_google_genai',m)
    with pytest.raises(ValueError): g.create_llm_client()


def test_rate_limiter_retry_and_quota_parsing(monkeypatch):
    class Clock:
        now = 0.0
        def __call__(self): return self.now
    clock = Clock(); sleeps = []
    def sleep(delay): sleeps.append(delay); clock.now += delay
    limiter = g._JudgeRateLimiter(2)
    monkeypatch.setattr(g.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(g.time, "sleep", sleep)
    limiter.acquire(); limiter.acquire(); limiter.acquire()
    assert sleeps and sleeps[-1] == pytest.approx(30.0)
    assert g._retry_delay_seconds(Exception("429 RESOURCE_EXHAUSTED retryDelay 7s"), 0) == 7
    assert g._retry_delay_seconds(Exception("ordinary error"), 0) is None
    monkeypatch.setenv("RAG_JUDGE_MAX_RETRIES", "2")
    attempts = iter([RuntimeError("429 retry in 3s"), "done"])
    monkeypatch.setattr(g, "_judge_limiter", lambda: type("L", (), {"acquire": lambda self: None})())
    def operation():
        value = next(attempts)
        if isinstance(value, Exception): raise value
        return value
    assert g._judge_call_sync(operation) == "done"
    assert sleeps[-1] == pytest.approx(3)


def test_retry_async_and_shared_limiter(monkeypatch):
    import asyncio
    monkeypatch.setenv("RAG_JUDGE_RPM", "11")
    first = g.get_shared_rate_limiter()
    assert first is g.get_shared_rate_limiter()
    monkeypatch.setenv("RAG_JUDGE_RPM", "12")
    assert g.get_shared_rate_limiter() is not first
    class L:
        async def acquire_async(self): pass
    monkeypatch.setattr(g, "_judge_limiter", lambda: L())
    monkeypatch.setenv("RAG_JUDGE_MAX_RETRIES", "1")
    original_sleep = asyncio.sleep
    monkeypatch.setattr(g.asyncio, "sleep", lambda delay: original_sleep(0))
    async def go():
        n = 0
        async def operation():
            nonlocal n
            n += 1
            if n == 1: raise RuntimeError("429")
            return "ok"
        return await g._judge_call_async(operation)
    assert asyncio.run(go()) == "ok"


def test_genai_client_factory_cache_and_initialization(monkeypatch):
    import sys, types
    g.get_genai_client.cache_clear()
    clients = []
    genai = types.ModuleType("google.genai")
    genai.Client = lambda **kw: clients.append(kw) or "client"
    genai.types = types.SimpleNamespace(HttpOptions=lambda **kw: kw)
    google = types.ModuleType("google"); google.__path__ = []; google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "configured")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", None)
    monkeypatch.setattr(config, "DISABLE_SSL_VERIFY", True)
    assert g.get_genai_client() == "client"
    assert g.get_genai_client() == "client" and len(clients) == 1
    assert clients[0]["http_options"]["client_args"] == {"verify": False}
    g.get_genai_client.cache_clear()
    c = g.GeminiClient(api_key="different")
    assert c._backend == "google-genai" and clients[-1]["api_key"] == "different"
    g.get_genai_client.cache_clear()


def test_embedding_backend_errors_and_config_generation(monkeypatch):
    c = bare(); c._client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kw: SimpleNamespace(text=None),
        embed_content=lambda **kw: SimpleNamespace(embeddings=[SimpleNamespace(values=[1, 2])])))
    assert c.generate_content("x") == ""
    assert c.get_embeddings(["x"], batch_size=1) == [[1.0, 2.0]]
    with pytest.raises(ValueError): c.get_embeddings(["x"], batch_size=0)
    c = bare("google-generativeai")
    c._client = SimpleNamespace(embed_content=lambda **kw: {"embedding": [1, 2]})
    assert c.get_embeddings(["x"], task_type="classification") == [[1., 2.]]


def test_retry_delay_variants_and_async_limiter(monkeypatch):
    from datetime import timedelta
    class Err(Exception): pass
    exc = Err("RESOURCE_EXHAUSTED"); exc.details = {"retryDelay": timedelta(seconds=6)}
    assert g._retry_delay_seconds(exc, 0) == 6
    exc.details = {"retryDelay": "9s"}
    assert g._retry_delay_seconds(exc, 0) == 9
    assert g._retry_delay_seconds(RuntimeError("429"), 3) == 8
    import asyncio
    invoked = []
    async def run_thread(fn):
        invoked.append(fn)
        fn()
    monkeypatch.setattr(g.asyncio, "to_thread", run_thread)
    asyncio.run(g._JudgeRateLimiter(3).acquire_async())
    assert invoked


def test_stream_legacy_empty_and_generation_configuration():
    c = bare("google-generativeai"); seen = {}
    class Model:
        def __init__(self, name, **kwargs): seen["init"] = (name, kwargs)
        def generate_content(self, prompt, **kwargs):
            seen["generate"] = kwargs
            return SimpleNamespace(text=None)
    c._client = SimpleNamespace(GenerativeModel=Model)
    assert c.generate_content("p", temperature=0.7) == ""
    assert seen["init"] == ("m", {})
    assert seen["generate"]["generation_config"] == {"temperature": 0.7}
    c._client.GenerativeModel = lambda *a, **k: SimpleNamespace(
        generate_content=lambda *a, **k: [SimpleNamespace(text=None), SimpleNamespace(text="x")])
    assert list(c.stream_content("p")) == ["x"]


def test_genai_embedding_response_shapes_and_factory(monkeypatch):
    c=bare()
    c._client=SimpleNamespace(models=SimpleNamespace(embed_content=lambda **kw: SimpleNamespace(embeddings=[SimpleNamespace(values=SimpleNamespace(to_py=lambda:[2,3]))])))
    assert c.get_embedding(" x ", task_type="fact-verification", output_dimensionality=2) == [2.,3.]
    assert g._normalize_task_type(None) is None
    monkeypatch.setattr(g, "GeminiClient", lambda **kw: kw)
    assert g.create_gemini_client("chosen") == {"model_name":"chosen"}


def test_legacy_sdk_constructor_and_missing_sdk(monkeypatch):
    import sys, types
    google = types.ModuleType("google"); google.__path__=[]
    gai = types.ModuleType("google.generativeai"); calls=[]
    gai.configure=lambda **kw: calls.append(kw)
    google.generativeai=gai
    monkeypatch.setitem(sys.modules,"google",google)
    monkeypatch.delitem(sys.modules,"google.genai",raising=False)
    monkeypatch.setitem(sys.modules,"google.generativeai",gai)
    monkeypatch.setattr(config,"GEMINI_API_KEY","old")
    monkeypatch.setattr(config,"GOOGLE_API_KEY",None)
    monkeypatch.setattr(g,"get_genai_client",lambda: (_ for _ in ()).throw(ImportError()))
    obj=g.GeminiClient()
    assert obj._backend=="google-generativeai" and calls==[{"api_key":"old"}]


def test_retry_exhaustion_and_nonquota_rethrow(monkeypatch):
    monkeypatch.setenv("RAG_JUDGE_MAX_RETRIES","0")
    monkeypatch.setattr(g,"_judge_limiter",lambda:type("L",(),{"acquire":lambda self:None})())
    with pytest.raises(RuntimeError,match="429"):
        g._judge_call_sync(lambda: (_ for _ in ()).throw(RuntimeError("429")))
    with pytest.raises(ValueError,match="no"):
        g._judge_call_sync(lambda: (_ for _ in ()).throw(ValueError("no")))
