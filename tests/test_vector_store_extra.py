import pytest
from src.rag.vector_store import VectorStoreManager

def test_vector_store_embedding_count_validation():
    store=VectorStoreManager()
    with pytest.raises(ValueError,match='Nombre d\'embeddings'):
        store._validate_embeddings([],1)

def test_vector_store_content_fallbacks():
    assert VectorStoreManager._content({'content':'c'})=='c'
    assert VectorStoreManager._content({'page_content':'p'})=='p'
