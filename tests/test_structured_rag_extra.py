from types import SimpleNamespace
import inspect, sys, types
import pytest
from src.llm import structured_rag as r
from src.models import RAGAnswer

def test_store_retrieval_and_result_compat(monkeypatch):
 class Store:
  def search(self,*a,**kw): assert kw=={'top_k':2,'min_score':.5}; return [{'text':'evidence','source':'s','score':.75}]
 class Agent:
  def run_sync(self,req): assert 'similarité=0.7500' in req; return SimpleNamespace(data={'answer':'ok','sources':[{'text':'evidence','source':'s','score':.75}],'grounded':True})
 monkeypatch.setattr(r,'_get_agent',lambda:Agent())
 a=r.generate_structured_answer('q',vector_store=Store(),top_k=2,min_score=.5)
 assert a.answer=='ok' and a.sources[0].source=='s'
 validated = r._result_output(SimpleNamespace(output=None,data={'answer':'x','sources':[{'text':'evidence','source':'s','score':.75}],'grounded':True}))
 assert validated.answer=='x' and validated.sources[0].source=='s'

def test_get_agent_signatures_and_cache(monkeypatch):
 r._agent=None; r._agent_model_key=None; monkeypatch.setattr(r,'_instrument_pydantic_ai',lambda:None)
 class Agent:
  def __init__(self, model, result_type=None, system_prompt=None): self.args=(model,result_type,system_prompt)
 m=types.ModuleType('pydantic_ai'); m.Agent=Agent; monkeypatch.setitem(sys.modules,'pydantic_ai',m)
 monkeypatch.setattr(r.config,'GEMINI_API_KEY','k')
 one=r._get_agent(); assert one is r._get_agent() and one.args[1] is RAGAnswer
 r._agent=None; r._agent_model_key=None
 class Wrapped:
  def __init__(self,*a,**kw):
   if 'output_type' in kw: raise TypeError()
   self.kw=kw
 m.Agent=Wrapped
 assert r._get_agent().kw.get('result_type') is RAGAnswer

def test_agent_missing_key_and_instrument_failure(monkeypatch):
 monkeypatch.setattr(r.config,'GEMINI_API_KEY',None); monkeypatch.setattr(r.config,'GOOGLE_API_KEY',None)
 monkeypatch.setitem(sys.modules,'pydantic_ai',types.SimpleNamespace(Agent=lambda *a,**k:None))
 r._agent=None; r._agent_model_key=None
 with pytest.raises(ValueError): r._get_agent()
 r._logfire_instrumented=False
 monkeypatch.setattr(r,'configure_observability',lambda:None)
 monkeypatch.setitem(sys.modules,'logfire',types.SimpleNamespace(instrument_pydantic_ai=lambda: (_ for _ in ()).throw(RuntimeError())))
 r._instrument_pydantic_ai(); assert not r._logfire_instrumented
