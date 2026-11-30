"""Structured RAG answers, with validated source chunks and safe tracing."""
from __future__ import annotations

import logging
from typing import Any

from src.llm.gemini_client import create_llm_client
from src.models import Chunk, RAGAnswer
from src.observability import span
from src.ssl_bypass import apply_ssl_bypass

apply_ssl_bypass()
_LOG = logging.getLogger(__name__)
SYSTEM_PROMPT = (
    "Réponds en français à partir du contexte fourni. Ne crée pas de faits ni de sources. "
    "Retourne une réponse concise. Si le contexte est insuffisant, indique-le clairement."
)


def _source_chunks(sources: list[dict[str, Any]] | None) -> list[Chunk]:
    """Validate retrieved documents before including them in the response."""
    result: list[Chunk] = []
    for i, source in enumerate(sources or []):
        try:
            value = dict(source)
            value.setdefault("chunk_index", i)
            result.append(Chunk.model_validate(value))
        except Exception as exc:
            _LOG.warning("Source RAG %d ignorée : %s", i, exc)
    return result


def _generate_text(client: Any, message: str) -> str:
    """Adapt generation across the project Gemini and LangChain clients."""
    if hasattr(client, "generate_content"):
        return str(client.generate_content(message, system_prompt=SYSTEM_PROMPT) or "")
    response = client.invoke(f"{SYSTEM_PROMPT}\n\n{message}")
    return str(getattr(response, "content", response) or "")


def generate_structured_answer(
    prompt: str, context: str, sources: list[dict[str, Any]], client: Any | None = None
) -> RAGAnswer:
    """Generate a context-grounded answer; abstain if usable sources are missing."""
    client = client or create_llm_client()
    message = f"Question : {prompt}\n\nContexte :\n{context}"
    with span("rag.structured_answer", context_length=len(context or "")):
        raw = _generate_text(client, message).strip()
    valid_sources = _source_chunks(sources)
    answer = raw or "Je ne dispose pas d’informations suffisantes dans le contexte."
    if not context.strip() or not valid_sources:
        return RAGAnswer(answer=answer, sources=[], grounded=False, abstained=True)
    return RAGAnswer(answer=answer, sources=valid_sources, grounded=True, abstained=False)
