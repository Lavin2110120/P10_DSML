import pytest
from pydantic import ValidationError
from src.models import Document, Chunk, RAGAnswer

def test_document_aliases_and_metadata():
    d=Document.model_validate({'page_content':' text ','metadata':{'source':'a.txt','page':2,'extra':1}})
    assert (d.text,d.source,d.page)==('text','a.txt',2)
    assert d.metadata['extra']==1
    assert Document.model_validate({'content':'hello'}).text=='hello'

def test_chunk_index_alias_sync_and_answer_constraints():
    c=Chunk.model_validate({'text':'abc','metadata':{'chunk_index':4}})
    assert c.chunk_index==4 and c.metadata['chunk_index']==4
    assert RAGAnswer(answer=' ok ',sources=[c]).answer=='ok'
    with pytest.raises(ValidationError): RAGAnswer(answer='')
    with pytest.raises(ValidationError): RAGAnswer(answer='ok',grounded=True)
    with pytest.raises(ValidationError): RAGAnswer(answer='ok',sources=[c],grounded=True,abstained=True)
