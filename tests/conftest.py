"""Fixtures communes hors ligne, alignées sur l'arborescence src du dépôt."""
from __future__ import annotations
import importlib.util
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("GOOGLE_API_KEY", "test-key")

class FakeIndex:
    def __init__(self, dimension):
        self.d = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)
    @property
    def ntotal(self): return len(self.vectors)
    def add(self, vectors): self.vectors = np.concatenate((self.vectors, np.asarray(vectors, dtype=np.float32)))
    def search(self, queries, k):
        scores = np.asarray(queries, dtype=np.float32) @ self.vectors.T
        count = min(k, self.ntotal)
        ids = np.argsort(-scores, axis=1)[:, :count]
        vals = np.take_along_axis(scores, ids, axis=1)
        if count < k:
            vals = np.pad(vals, ((0, 0), (0, k-count)), constant_values=-np.inf)
            ids = np.pad(ids, ((0, 0), (0, k-count)), constant_values=-1)
        return vals, ids.astype(np.int64)

def _index_write(index, path):
    with open(path, "wb") as stream: pickle.dump((index.d, index.vectors), stream)
def _index_read(path):
    with open(path, "rb") as stream: dimension, vectors = pickle.load(stream)
    index = FakeIndex(dimension); index.add(vectors); return index
def _normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms != 0)

try:
    import faiss  # noqa: F401
except ImportError:
    faiss = types.ModuleType("faiss")
    faiss.IndexFlatIP, faiss.write_index, faiss.read_index, faiss.normalize_L2 = FakeIndex, _index_write, _index_read, _normalize
    sys.modules["faiss"] = faiss

@pytest.fixture
def project_root(): return ROOT

@pytest.fixture
def fake_index_class(): return FakeIndex

# Optional external APIs used by the actual project are represented with narrow offline stubs.
try:
    import langchain_core.embeddings  # noqa: F401
except ImportError:
    core=types.ModuleType("langchain_core"); core.__path__=[]
    le=types.ModuleType("langchain_core.embeddings"); le.Embeddings=type("Embeddings",(),{})
    sys.modules["langchain_core"]=core; sys.modules["langchain_core.embeddings"]=le
try:
    import google.genai  # noqa: F401
except ImportError:
    google=types.ModuleType("google"); google.__path__=[]
    genai=types.ModuleType("google.genai"); genai.__path__=[]
    gt=types.ModuleType("google.genai.types")
    class EmbedContentConfig:
        def __init__(self,**kwargs): self.__dict__.update(kwargs)
    gt.EmbedContentConfig=EmbedContentConfig
    genai.types=gt; sys.modules.update({"google":google,"google.genai":genai,"google.genai.types":gt})
