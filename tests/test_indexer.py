import json
import pytest
from src.ingestion import indexer


def test_validation_normalizes_and_skips_invalid(caplog):
    got = indexer._validated_documents([{'text': ' good  text ', 'source': 'a'}, {'text': ''}, 'bad'])
    assert len(got) == 1 and got[0]['text'] == 'good text'
    assert 'ignoré' in caplog.text
    with pytest.raises(ValueError): indexer._validated_documents({})


def test_validation_contract_for_extra_cases():
    assert indexer._validated_documents([{'content': 'legacy content'}])[0]['text'] == 'legacy content'
    with pytest.raises(ValueError): indexer._validated_documents(None)


def test_indexer_passes_chunks_to_store(monkeypatch, tmp_path, capsys):
    path = tmp_path / 'docs.json'
    path.write_text(json.dumps([{'text': 'A long record for indexing with enough content.', 'source': 'x'}]))
    captured = {}
    monkeypatch.setattr(indexer, 'chunk_documents', lambda docs: [{'text': 'A valid chunk of more than twenty chars', 'chunk_index': 0}])

    class Store:
        def create_index_from_documents(self, chunks):
            captured['chunks'] = chunks
            return True

    monkeypatch.setattr(indexer, 'VectorStoreManager', Store)
    assert indexer.run_indexing(path) is None
    assert captured['chunks'][0]['text'].startswith('A valid')
    assert '1 chunks' in capsys.readouterr().out


def test_indexer_errors(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError): indexer.run_indexing(tmp_path / 'none')
    path = tmp_path / 'empty.json'
    path.write_text('[]')
    with pytest.raises(ValueError, match='Aucun chunk'): indexer.run_indexing(path)
    with pytest.raises(ValueError, match='positif'): indexer.run_indexing(path, limit=0)