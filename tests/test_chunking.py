import pytest
from src.ingestion.data_loader import normalize_text, chunk_text, chunk_document, chunk_documents

def test_normalize_and_chunk_settings():
    assert normalize_text(' a\t b\r\n\n\n c\ufeff ')=='a b\n\nc'
    assert chunk_text('  ')==[]
    with pytest.raises(ValueError): chunk_text('x',0,0)
    with pytest.raises(ValueError): chunk_text('x',4,4)

def test_chunk_sizes_overlap_and_boundaries():
    text='First sentence. Second sentence. Third sentence.'
    chunks=chunk_text(text,20,3)
    assert len(chunks)>1 and all(len(c)<=20 for c in chunks)
    assert all(c.strip() for c in chunks)

def test_chunk_metadata_validation_and_short_dedup():
    result=chunk_document({'content':'abcdefghijklmnopqrstuvwxyz','source':'x'},10,1)
    assert result and result[0]['metadata']['source']=='x' and result[0]['chunk_index']==0
    docs=chunk_documents([{'text':'This is a sufficiently long first record.','source':'x','page':1},{'text':'This is a sufficiently long first record.','source':'x','page':2}])
    assert len(docs)==1
    assert chunk_document({'metadata':{}})==[]
