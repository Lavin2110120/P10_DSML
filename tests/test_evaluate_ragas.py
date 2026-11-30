import json
import pandas as pd
import pytest
from src import config
from src.evaluation import evaluate_ragas as e

def test_load_qa_dataset_and_validation(tmp_path):
    f=tmp_path/'q.csv'; pd.DataFrame({'question':[' q ','',None],'reference':['truth','x','z'],'catégorie':['A',None,'B']}).to_csv(f,index=False)
    qa,category=e.load_qa_dataset(f)
    assert category and qa==[{'question':'q','ground_truth':'truth','category':'A'}]
    with pytest.raises(FileNotFoundError): e.load_qa_dataset(tmp_path/'missing')
    pd.DataFrame({'q':['x']}).to_csv(f,index=False)
    with pytest.raises(ValueError): e.load_qa_dataset(f)

def test_cache_reader_tolerates_bad_jsonl(tmp_path,caplog):
    p=tmp_path/'cache.jsonl'; p.write_text('{bad}\n'+json.dumps({'key':'k','response':'x'})+'\n{}\n')
    assert e._cache_read(p)=={'k':{'key':'k','response':'x'}} and 'ignorée' in caplog.text

def test_build_ragas_dataset_cache_and_mocked_services(monkeypatch,tmp_path):
    monkeypatch.setattr(config,'ANSWERS_CACHE_FILE',tmp_path/'cache.jsonl'); monkeypatch.setattr(config,'SEARCH_K',2)
    monkeypatch.setattr(e.project_embeddings,'get_embedding_model_name',lambda:'local:e5')
    class Store:
        def load(self): pass
        def search(self,q,top_k): return [{'text':'context'}]
    class LLM:
        def generate_content(self,p): return 'answer'
    monkeypatch.setattr(e,'VectorStoreManager',Store); monkeypatch.setattr(e,'GeminiClient',LLM)
    records=e.build_ragas_dataset([{'question':'q','ground_truth':'truth','category':'NBA'}])
    assert records[0]['response']=='answer' and records[0]['reference']=='truth'
    records2=e.build_ragas_dataset([{'question':'q'}],reuse_cache=True)
    assert records2[0]['response']=='answer'

def test_ragas_embedding_adapter(monkeypatch):
    import sys,types
    core=types.ModuleType('langchain_core'); core.__path__=[]
    embmod=types.ModuleType('langchain_core.embeddings'); embmod.Embeddings=type('Embeddings',(),{})
    monkeypatch.setitem(sys.modules,'langchain_core',core); monkeypatch.setitem(sys.modules,'langchain_core.embeddings',embmod)
    monkeypatch.setattr(e.project_embeddings,'get_embeddings',lambda texts,kind:[[1,2] for _ in texts])
    emb=e._ragas_embeddings(); assert emb.embed_documents(['x'])==[[1,2]] and emb.embed_query('x')==[1,2]

def test_evaluate_adapter(monkeypatch):
    class Wrap:
        def __init__(self,obj): self.obj=obj
    class DS:
        @classmethod
        def from_list(cls,records): return records
    class Metric:
        def __init__(self): pass
    monkeypatch.setattr(e,'create_llm_client',lambda **kw:'judge')
    import sys,types
    r=types.ModuleType('ragas'); r.EvaluationDataset=DS; r.evaluate=lambda **kw:kw
    emb=types.ModuleType('ragas.embeddings'); emb.LangchainEmbeddingsWrapper=Wrap
    llm=types.ModuleType('ragas.llms'); llm.LangchainLLMWrapper=Wrap
    metrics=types.ModuleType('ragas.metrics')
    for n in ('AnswerRelevancy','ContextPrecision','ContextRecall','Faithfulness'): setattr(metrics,n,Metric)
    monkeypatch.setitem(sys.modules,'ragas',r); monkeypatch.setitem(sys.modules,'ragas.embeddings',emb); monkeypatch.setitem(sys.modules,'ragas.llms',llm); monkeypatch.setitem(sys.modules,'ragas.metrics',metrics)
    result=e.evaluate([{'user_input':'q','response':'a','retrieved_contexts':[]}])
    assert len(result['metrics'])==4 and result['llm'].obj=='judge'
