from types import SimpleNamespace
import asyncio, sys, types
import pytest
from src import config
from src.llm import gemini_client as g

def bare(backend='google-genai'):
 c=object.__new__(g.GeminiClient); c._backend=backend; c.model_name='m'; c.embedding_model_name='emb'; return c

def test_factory_ssl_fallbacks(monkeypatch):
 g.get_genai_client.cache_clear(); monkeypatch.setattr(config,'GEMINI_API_KEY','x'); monkeypatch.setattr(config,'GOOGLE_API_KEY',None); monkeypatch.setattr(config,'DISABLE_SSL_VERIFY',True)
 calls=[]; genai=types.ModuleType('google.genai'); genai.Client=lambda **kw:calls.append(kw) or 'client'; genai.types=SimpleNamespace(HttpOptions=lambda **kw: (_ for _ in ()).throw(TypeError()))
 google=types.ModuleType('google'); google.__path__=[]; google.genai=genai
 monkeypatch.setitem(sys.modules,'google',google); monkeypatch.setitem(sys.modules,'google.genai',genai)
 assert g.get_genai_client()=='client' and calls[0]['http_options'] is None
 g.get_genai_client.cache_clear()

def test_init_custom_api_and_no_sdk(monkeypatch):
 monkeypatch.setattr(config,'GEMINI_API_KEY','key'); monkeypatch.setattr(config,'GOOGLE_API_KEY',None); monkeypatch.setattr(config,'DISABLE_SSL_VERIFY',False)
 genai=types.ModuleType('google.genai'); genai.Client=lambda **kw:SimpleNamespace(kw=kw); genai.types=SimpleNamespace()
 google=types.ModuleType('google'); google.__path__=[]; google.genai=genai
 monkeypatch.setitem(sys.modules,'google',google); monkeypatch.setitem(sys.modules,'google.genai',genai)
 assert g.GeminiClient(api_key='other')._client.kw['api_key']=='other'

def test_embedding_legacy_shapes_and_task_config():
 c=bare('google-generativeai'); calls=[]
 c._client=SimpleNamespace(embed_content=lambda **kw:calls.append(kw) or {'embedding':[1,2]})
 assert c.get_embeddings(['x'],task_type='clustering',output_dimensionality=2)==[[1.,2.]]
 assert calls[0]['model']=='models/emb' and calls[0]['output_dimensionality']==2
 c=bare(); c._client=SimpleNamespace(models=SimpleNamespace(embed_content=lambda **kw:SimpleNamespace(embeddings=[SimpleNamespace(values=[3,4])])))
 assert c.get_embeddings(['x'])[0]==[3.,4.]

def test_retry_async_exhaust_and_limiter(monkeypatch):
 monkeypatch.setenv('RAG_JUDGE_MAX_RETRIES','0'); monkeypatch.setattr(g,'_judge_limiter',lambda:SimpleNamespace(acquire_async=lambda:asyncio.sleep(0)))
 async def run():
  async def bad(): raise ValueError('x')
  with pytest.raises(ValueError): await g._judge_call_async(bad)
 asyncio.run(run())
 assert g._retry_delay_seconds(RuntimeError('429'),3)==8
 assert g._retry_delay_seconds(RuntimeError('bad'),0) is None

def test_agent_tools_unavailable_key_required(monkeypatch):
 monkeypatch.setattr(config,'GEMINI_API_KEY',None); monkeypatch.setattr(config,'GOOGLE_API_KEY',None)
 with pytest.raises(ValueError): g.create_llm_client()
