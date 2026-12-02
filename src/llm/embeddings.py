"""Provider-aware embedding helpers for indexing, retrieval, and RAGAS."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal, Sequence

from src import config
from src.ssl_bypass import apply_ssl_bypass

# The project policy explicitly disables certificate verification.
apply_ssl_bypass()

EmbeddingKind = Literal["passage", "query"]


def get_embedding_model_name() -> str:
    """Return a stable provider-qualified name for caches and index metadata."""
    provider = getattr(config, "EMBEDDING_PROVIDER", "gemini").lower()
    if provider == "local":
        return f"local:{config.EMBEDDING_MODEL}"
    if provider == "gemini":
        return f"gemini:{config.GEMINI_EMBEDDING_MODEL}"
    raise ValueError(f"Fournisseur d'embeddings inconnu : {provider}")


@lru_cache(maxsize=1)
def _local_embedding_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Le fournisseur local nécessite sentence-transformers (pip install sentence-transformers)."
        ) from exc
    model_name = getattr(config, "EMBEDDING_MODEL", config.EMBEDDING_MODEL_LOCAL)
    return SentenceTransformer(str(model_name))


def _gemini_embeddings(texts: list[str], kind: EmbeddingKind) -> list[list[float]]:
    if not (config.GEMINI_API_KEY or config.GOOGLE_API_KEY):
        raise ValueError("GEMINI_API_KEY doit être définie pour calculer les embeddings Gemini.")
    from src.llm.gemini_client import GeminiClient

    task_type = "RETRIEVAL_DOCUMENT" if kind == "passage" else "RETRIEVAL_QUERY"
    return GeminiClient().get_embeddings(
        texts,
        task_type=task_type,
        output_dimensionality=int(config.EMBEDDING_DIM),
    )


def _local_embeddings(texts: list[str], kind: EmbeddingKind) -> list[list[float]]:
    # E5 models require task prefixes; queries and indexed passages must differ.
    prefix = "passage: " if kind == "passage" else "query: "
    model = _local_embedding_model()
    vectors = model.encode(
        [prefix + text for text in texts],
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    return [[float(value) for value in vector] for vector in vectors]


def get_embeddings(texts: Sequence[str], kind: EmbeddingKind = "passage") -> list[list[float]]:
    """Return vectors for passages or queries using the configured provider."""
    if kind not in {"passage", "query"}:
        raise ValueError("kind doit être 'passage' ou 'query'.")
    prepared = [str(text or "").strip() or " " for text in texts]
    if not prepared:
        return []
    provider = getattr(config, "EMBEDDING_PROVIDER", "gemini").lower()
    if provider == "local":
        vectors = _local_embeddings(prepared, kind)
    elif provider == "gemini":
        vectors = _gemini_embeddings(prepared, kind)
    else:
        raise ValueError(f"Fournisseur d'embeddings inconnu : {provider}")
    expected_dim = int(config.EMBEDDING_DIM)
    for index, vector in enumerate(vectors):
        if len(vector) != expected_dim:
            raise ValueError(
                f"Dimension d'embedding inattendue ({len(vector)} au lieu de {expected_dim}) "
                f"pour le vecteur {index}; vérifiez EMBEDDING_DIM et le modèle configuré."
            )
    if len(vectors) != len(prepared):
        raise ValueError(f"Nombre d'embeddings incohérent : {len(vectors)} au lieu de {len(prepared)}.")
    return vectors
