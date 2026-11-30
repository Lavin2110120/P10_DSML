import pytest
from src.ingestion.indexer import _validated_documents

def test_validation_contract_for_extra_cases():
    assert _validated_documents([{'content':'legacy content'}])[0]['text']=='legacy content'
    with pytest.raises(ValueError): _validated_documents(None)
