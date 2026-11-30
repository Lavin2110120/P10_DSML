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
