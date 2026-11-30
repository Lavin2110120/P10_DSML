from types import SimpleNamespace
import pytest
from src.llm.gemini_client import GeminiClient
from src.llm import gemini_client as g

def test_import_paths_and_gemini_generation():
    from src.ingestion.data_loader import chunk_text
    from src.rag.vector_store import VectorStoreManager
    assert chunk_text('abc')==['abc'] and VectorStoreManager
    c=object.__new__(GeminiClient); c._backend='google-genai'; c.model_name='m'; c._client=SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw:SimpleNamespace(text='mock answer')))
    assert c.generate_content('prompt')=='mock answer'

def test_gemini_batch_vector_response():
    c=object.__new__(GeminiClient); c._backend='google-genai'; c.embedding_model_name='embed'
    c._client=SimpleNamespace(models=SimpleNamespace(embed_content=lambda **kw:SimpleNamespace(embeddings=[[.1,.2] for _ in kw['contents']])))
    assert c.get_embeddings(['a','b'])==[[.1,.2],[.1,.2]]
