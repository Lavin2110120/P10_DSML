from src import config

def test_provider_and_paths_are_consistent():
    assert config.EMBEDDING_PROVIDER in {'local','gemini'}
    assert config.EMBEDDING_DIM>0 and config.SEARCH_K>0
    assert config.RAW_DATA_DIR==config.DATA_RAW_DIR
    assert config.PROCESSED_DATA_DIR==config.DATA_PROCESSED_DIR
    assert config.FAISS_INDEX_FILE.parent==config.VECTOR_DB_DIR
