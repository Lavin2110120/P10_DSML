from src.models import Chunk
from src.llm.structured_rag import _source_chunks

def test_streamed_app_helpers_and_source_chunk_schema():
    chunks=_source_chunks([{'text':'context','source':'doc','metadata':{'page':1}}])
    assert len(chunks)==1 and chunks[0].metadata['source']=='doc'
    c=Chunk.model_validate({'text':'another valid chunk','source':'source'})
    assert c.chunk_index==0
