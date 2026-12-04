import pytest
from src import config
from src.llm import embeddings

def test_provider_names_and_empty_validation(monkeypatch):
    monkeypatch.setattr(config,'EMBEDDING_PROVIDER','local')
    monkeypatch.setattr(config,'EMBEDDING_MODEL','e5')
    assert embeddings.get_embedding_model_name()=='local:e5'
    assert embeddings.get_embeddings([])==[]
    with pytest.raises(ValueError): embeddings.get_embeddings(['x'],kind='bad')
    monkeypatch.setattr(config,'EMBEDDING_PROVIDER','what')
    with pytest.raises(ValueError): embeddings.get_embedding_model_name()

def test_local_embedding_prefix_and_output(monkeypatch):
    class Model:
        def encode(self, texts, **kwargs):
            assert texts==['passage: hello','passage:  ']
            return [[1,2],[3,4]]
    monkeypatch.setattr(embeddings,'_local_embedding_model',lambda:Model())
    monkeypatch.setattr(config,'EMBEDDING_PROVIDER','local'); monkeypatch.setattr(config,'EMBEDDING_DIM',2)
    assert embeddings.get_embeddings([' hello ',''])==[[1.0,2.0],[3.0,4.0]]

def test_gemini_routes_task_and_validates_dimensions(monkeypatch):
    monkeypatch.setattr(config,'EMBEDDING_PROVIDER','gemini'); monkeypatch.setattr(config,'EMBEDDING_DIM',2)
    monkeypatch.setattr(config,'GEMINI_API_KEY','key')
    seen={}
    class Client:
        def get_embeddings(self, texts, **kwargs):
            seen['texts'] = texts
            seen.update(kwargs)
            return [[1, 2] for _ in texts]
    monkeypatch.setattr('src.llm.gemini_client.GeminiClient',Client)
    assert embeddings.get_embeddings(['q'],kind='query')==[[1,2]]
    assert seen == {'texts': ['q'], 'task_type': 'RETRIEVAL_QUERY', 'output_dimensionality': 2}
    with pytest.raises(ValueError):
        monkeypatch.setattr(embeddings,'_gemini_embeddings',lambda *a:[[1]])
        embeddings.get_embeddings(['q'])
