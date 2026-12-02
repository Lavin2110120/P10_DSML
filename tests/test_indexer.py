import json
import pytest
from src.ingestion import indexer

def test_validation_normalizes_and_skips_invalid(caplog):
    got=indexer._validated_documents([{'text':' good  text ','source':'a'},{'text':''},'bad'])
    assert len(got)==1 and got[0]['text']=='good text'
    assert 'ignoré' in caplog.text
    with pytest.raises(ValueError): indexer._validated_documents({})

def test_indexer_passes_chunks_to_store(monkeypatch,tmp_path,capsys):
    path=tmp_path/'docs.json'; path.write_text(json.dumps([{'text':'A long record for indexing with enough content.','source':'x'}]))
    captured={}
    monkeypatch.setattr(indexer,'chunk_documents',lambda docs:[{'text':'A valid chunk of more than twenty chars','chunk_index':0}])
    class Store:
        def create_index_from_documents(self,chunks): captured['chunks']=chunks; return True
    monkeypatch.setattr(indexer,'VectorStoreManager',Store)
    assert indexer.run_indexing(path) is None
    assert captured['chunks'][0]['text'].startswith('A valid')
    assert '1 chunks' in capsys.readouterr().out

def test_indexer_errors(monkeypatch,tmp_path):
    with pytest.raises(FileNotFoundError): indexer.run_indexing(tmp_path/'none')
    path=tmp_path/'empty.json'; path.write_text('[]')
    with pytest.raises(ValueError,match='Aucun chunk'): indexer.run_indexing(path)
    with pytest.raises(ValueError,match='positif'): indexer.run_indexing(path,limit=0)


def test_indexer_invalid_chunk_and_store_interrupted(monkeypatch, tmp_path, capsys):
    source = tmp_path / "docs.json"
    source.write_text(json.dumps([{"text":"valid document content long enough", "source":"s"}]))
    monkeypatch.setattr(indexer, "chunk_documents", lambda docs: [{"text":""}, "invalid"])
    with pytest.raises(ValueError, match="Aucun chunk"):
        indexer.run_indexing(source)
    monkeypatch.setattr(indexer, "chunk_documents", lambda docs: [{"text":"This is a valid chunk of sufficient length"}])
    class Interrupted:
        def create_index_from_documents(self, chunks): return False
    monkeypatch.setattr(indexer, "VectorStoreManager", Interrupted)
    indexer.run_indexing(source, limit=1)
    assert "interrompue" in capsys.readouterr().out


def test_indexer_default_and_json_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(indexer, "DATA_PROCESSED_DIR", tmp_path)
    default = tmp_path / "documents.json"
    default.write_text("{}")
    with pytest.raises(ValueError, match="liste JSON"):
        indexer.run_indexing()
    bad = tmp_path / "bad.json"; bad.write_text("{")
    with pytest.raises(json.JSONDecodeError): indexer.run_indexing(bad)


def test_indexer_relative_path_and_validated_chunk_skipping(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(indexer.config, "PROJECT_ROOT", tmp_path)
    source=tmp_path/"relative.json"; source.write_text(json.dumps([{"text":"a sufficiently long source document", "source":"s"}]))
    monkeypatch.setattr(indexer, "chunk_documents", lambda docs: ["bad", {"text":"A valid and sufficiently long chunk"}])
    class Store:
        def create_index_from_documents(self, chunks): return True
    monkeypatch.setattr(indexer,"VectorStoreManager",Store)
    indexer.run_indexing("relative.json")
    assert "Chunk 0 ignoré" in caplog.text
