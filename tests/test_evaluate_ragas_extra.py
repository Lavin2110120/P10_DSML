import logging, json, sys, types
import pandas as pd
import pytest
from src import config
from src.evaluation import evaluate_ragas as e

def test_limiter_retry_safe_error_and_keys(monkeypatch):
 now=[0.]; sleeps=[]
 lim=e.SlidingWindowRateLimiter(1,10,clock=lambda:now[0],sleep=lambda d:(sleeps.append(d),now.__setitem__(0,now[0]+d)))
 lim.acquire(); lim.acquire(); assert sleeps
 with pytest.raises(ValueError): e.SlidingWindowRateLimiter(0)
 monkeypatch.setattr(config,'GEMINI_API_KEY','secret'); assert '[MASQUÉ]' in e._safe_error(RuntimeError('secret'))
 assert e._retry_delay(RuntimeError('503 unavailable'),0,1)==5
 assert e._retry_delay(RuntimeError('other'),0,1) is None
 assert e._cache_key('q','a','r') != e._cache_key('q','b','r')

def test_cache_os_error_and_generate_agent(monkeypatch,tmp_path):
 p=tmp_path/'unreadable'; p.mkdir(); assert e._read_cache(p)=={}
 class Out: answer='typed'; sources=['source']
 class Agent:
  def run_sync(self,p): return types.SimpleNamespace(output=Out())
 assert e._generate_answer('q',['ctx'],'m',None,Agent(),e.SlidingWindowRateLimiter(),0,0)=={'answer':'typed','sources':['source']}

def test_build_agent_fallback_and_invalid_context(monkeypatch,tmp_path):
 monkeypatch.setenv('RAG_EVAL_PYDANTIC_AI','0')
 class S:
  def load(self): pass
  def search(self,*a,**k): return [{'content':' c '}, {'page_content':' ' }]
 class L:
  def generate_content(self,*a,**k): return 'answer'
 rows=e.build_ragas_dataset([{'question':'q'}],store=S(),llm=L(),cache_path=tmp_path/'c')
 assert rows[0]['contexts']==[' c ']
 assert e._generate_answer('q',[],'m',L(),None,e.SlidingWindowRateLimiter(),0,0)['sources']==[]

def test_ragas_helpers_capture_and_error_selection():
 h=e._RagasErrorCapture(); h.emit(logging.LogRecord('x',logging.WARNING,'',1,'job failed',(),None)); assert h.errors
 assert e._first_ragas_error(None,pd.DataFrame(),['seen'])=='seen'
 assert e._first_ragas_error(None,pd.DataFrame({'error':['bad']}))=='bad'
 assert e._first_ragas_error(types.SimpleNamespace(errors=[[None,'object failed']]),pd.DataFrame())=='object failed'

def test_evaluate_no_reference_compat_metrics(monkeypatch):
 class Wrap:
  def __init__(self,obj): self.obj=obj
 class Dataset:
  @classmethod
  def from_list(cls,x): return x
 class Run:
  def __init__(self,**kw): pass
 class Result:
  def to_pandas(self): return pd.DataFrame({'faithfulness':[.3],'answer_relevancy':[.4],'llm_context_precision_without_reference':[.5]})
 def ev(**kw): return Result()
 rag=types.ModuleType('ragas'); rag.EvaluationDataset=Dataset; rag.evaluate=ev; rag.RunConfig=Run
 for name,cls in [('ragas.embeddings','LangchainEmbeddingsWrapper'),('ragas.llms','LangchainLLMWrapper')]:
  mod=types.ModuleType(name); setattr(mod,cls,Wrap); monkeypatch.setitem(sys.modules,name,mod)
 metrics=types.ModuleType('ragas.metrics')
 for n in ['AnswerRelevancy','ContextPrecision','ContextRecall','Faithfulness','LLMContextPrecisionWithoutReference']:
  setattr(metrics,n,type(n,(),{}))
 monkeypatch.setitem(sys.modules,'ragas.metrics',metrics); monkeypatch.setitem(sys.modules,'ragas.run_config',types.SimpleNamespace(RunConfig=Run)); monkeypatch.setitem(sys.modules,'ragas',rag)
 monkeypatch.setattr(e,'_ragas_embeddings',lambda:object())
 out=e.evaluate([{'status':'ok','question':'q','answer':'a','contexts':['c'],'reference':''}],judge=object())
 assert out.iloc[0]['context_precision']==.5 and pd.isna(out.iloc[0]['context_recall'])
