import json
import pytest
from src import config
from src.rag.vector_store import VectorStoreManager


def configure(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'EMBEDDING_DIM', 2)
    monkeypatch.setattr(config, 'EMBEDDING_PROVIDER', 'local')
    monkeypatch.setattr(config, 'EMBEDDING_MODEL', 'fake')
    monkeypatch.setattr(config, 'DATA_PROCESSED_DIR', tmp_path / 'processed')
    monkeypatch.setattr(config, 'FAISS_INDEX_FILE', tmp_path / 'idx' / 'index.bin')
    monkeypatch.setattr(config, 'METADATA_FILE', tmp_path / 'idx' / 'metadata.json')
    monkeypatch.setattr('src.rag.vector_store.get_embeddings',
                        lambda texts, kind: [[1, 0] if 'one' in x else [0, 1] for x in texts])


def test_index_save_reload_and_search(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path)
    docs = [{'text': 'one document'}, {'text': 'two document'}]
    store = VectorStoreManager(); assert store.create_index_from_documents(docs)
    loaded = VectorStoreManager(); loaded.load()
    assert loaded.search('one query', top_k=1) == [{'text': docs[0]['text'], 'score': pytest.approx(1.0)}]
    with pytest.raises(ValueError): loaded.search('q', 0)


def test_validations_and_missing_files(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path)
    store = VectorStoreManager()
    with pytest.raises(ValueError): store.create_index_from_documents([])
    with pytest.raises(ValueError): store._validate_embeddings([[1]], 1)
    with pytest.raises(ValueError): store._validate_embeddings([], 1)
    with pytest.raises(FileNotFoundError): store.load()
    with pytest.raises(RuntimeError): store.save()


def test_mismatched_index_metadata(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path)
    config.FAISS_INDEX_FILE.parent.mkdir(parents=True)
    config.METADATA_FILE.write_text(json.dumps({'embedding_model': 'different', 'documents': []}))
    config.FAISS_INDEX_FILE.write_bytes(b'x')
    with pytest.raises(ValueError, match='Réindexez'): VectorStoreManager().load()


def test_embedding_count_validation_and_empty_content(monkeypatch, tmp_path):
    configure(monkeypatch, tmp_path)
    store = VectorStoreManager()
    with pytest.raises(ValueError, match="Nombre d'embeddings"): store._validate_embeddings([], 1)
    with pytest.raises(ValueError, match='non vide'): store.create_index_from_documents([{'text': '  '}])
    assert VectorStoreManager._content({'content': 'c'}) == 'c'
    assert VectorStoreManager._content({'page_content': 'p'}) == 'p'