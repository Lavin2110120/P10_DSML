"""RAG unifié avec retrieval FAISS et réponse validée par Pydantic AI."""
from __future__ import annotations

import inspect
import json
import logging
import os
from typing import Any

from src import config
from src.models import Chunk, RAGAnswer
from src.observability import configure as configure_observability
from src.rag.vector_store import VectorStoreManager

_LOG = logging.getLogger(__name__)
SYSTEM_PROMPT = (
    "Tu es un assistant RAG. Réponds en français et uniquement à partir du contexte fourni. "
    "N'invente aucun fait ni aucune source. Retourne un objet RAGAnswer valide : answer doit être "
    "une réponse concise, sources doit reprendre les sources fournies, grounded doit être vrai, "
    "abstained doit être faux. Si le contexte ne permet pas de répondre, dis-le clairement."
)
ABSTENTION_MESSAGE = "Je ne dispose pas d’informations suffisamment pertinentes pour répondre à cette question."

_agent: Any | None = None
_agent_model_key: tuple[str, str] | None = None
_logfire_instrumented = False


def _instrument_pydantic_ai() -> None:
    """Install Logfire instrumentation when available/configurable, without blocking RAG."""
    global _logfire_instrumented
    if _logfire_instrumented:
        return
    try:
        configure_observability()
        import logfire
        logfire.instrument_pydantic_ai()
        _logfire_instrumented = True
    except Exception as exc:  # optional observability must never disable answering
        _LOG.debug("Instrumentation Pydantic AI indisponible : %s", exc)


def _get_agent() -> Any:
    """Create a compatible Agent across pydantic-ai output_type/result_type APIs."""
    global _agent, _agent_model_key
    try:
        from pydantic_ai import Agent
    except ImportError as exc:
        raise ImportError("Installez pydantic-ai (déclaré dans pyproject.toml) pour utiliser le RAG structuré.") from exc

    model_name = str(getattr(config, "GEMINI_MODEL", getattr(config, "GENERATION_MODEL", "gemini-2.5-flash")))
    model_id = model_name if ":" in model_name else f"google-gla:{model_name}"
    api_key = config.GEMINI_API_KEY or config.GOOGLE_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY (ou GOOGLE_API_KEY) doit être définie pour utiliser Gemini.")
    key = (model_id, str(api_key))
    if _agent is not None and _agent_model_key == key:
        return _agent
    # google-gla reads GOOGLE_API_KEY; project config also accepts GEMINI_API_KEY.
    os.environ.setdefault("GOOGLE_API_KEY", str(api_key))

    _instrument_pydantic_ai()
    try:
        signature = inspect.signature(Agent)
        parameters = signature.parameters
    except (TypeError, ValueError):
        parameters = {}
    output_kw = "output_type" if "output_type" in parameters else "result_type"
    try:
        _agent = Agent(model_id, **{output_kw: RAGAnswer, "system_prompt": SYSTEM_PROMPT})
    except TypeError:
        # Compatibility for callable/signature wrappers which do not expose the
        # constructor's parameters through inspect.signature.
        alternate_kw = "result_type" if output_kw == "output_type" else "output_type"
        _agent = Agent(model_id, **{alternate_kw: RAGAnswer, "system_prompt": SYSTEM_PROMPT})
    _agent_model_key = key
    return _agent


def _source_chunks(sources: list[dict[str, Any]] | None) -> list[Chunk]:
    """Validate retrieved documents while preserving additional metadata like score."""
    result: list[Chunk] = []
    for i, source in enumerate(sources or []):
        try:
            value = dict(source)
            value.setdefault("chunk_index", i)
            result.append(Chunk.model_validate(value))
        except Exception as exc:
            _LOG.warning("Source RAG %d ignorée : %s", i, exc)
    return result


def _render_context(chunks: list[Chunk]) -> str:
    blocks: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        label = chunk.source or chunk.metadata.get("source") or f"source {i}"
        score = getattr(chunk, "score", None)
        suffix = f" (similarité={float(score):.4f})" if score is not None else ""
        blocks.append(f"[{i}] {label}{suffix}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def _result_output(result: Any) -> RAGAnswer:
    """Extract and validate output for both current and older Pydantic AI results."""
    output = getattr(result, "output", None)
    if output is None:
        output = getattr(result, "data", result)
    return output if isinstance(output, RAGAnswer) else RAGAnswer.model_validate(output)


def generate_structured_answer(
    prompt: str,
    context: str | None = None,
    sources: list[dict[str, Any]] | None = None,
    client: Any | None = None,
    *,
    vector_store: VectorStoreManager | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
) -> RAGAnswer:
    """Retrieve evidence and generate a validated RAGAnswer.

    For new callers, pass only ``prompt`` and optionally a ``vector_store``;
    retrieval uses ``vector_store.search(..., top_k=..., min_score=...)``.
    ``context``/``sources`` and ``client`` remain accepted for compatibility with
    earlier evaluation callers. Gemini credentials are read from GEMINI_API_KEY
    (or its GOOGLE_API_KEY alias); pydantic-ai's Google integration also accepts
    GOOGLE_API_KEY. The provider model is ``google-gla:<GEMINI_MODEL>``.
    """
    if sources is None:
        store = vector_store or VectorStoreManager()
        retrieved = store.search(prompt, top_k=top_k, min_score=min_score)
    else:
        retrieved = sources
    valid_sources = _source_chunks(retrieved)
    usable_context = context.strip() if context is not None else _render_context(valid_sources)

    # Abstain before any model construction or network call if retrieval failed
    # the cutoff or all returned source records failed validation.
    if not valid_sources or not usable_context:
        return RAGAnswer(answer=ABSTENTION_MESSAGE, sources=[], grounded=False, abstained=True)

    if client is not None:
        # Legacy injected clients are supported while all default application
        # calls use Pydantic AI's typed Agent path.
        message = f"Question : {prompt}\n\nContexte :\n{usable_context}"
        raw = str(client.generate_content(message, system_prompt=SYSTEM_PROMPT) or "")
        return RAGAnswer(answer=raw.strip() or ABSTENTION_MESSAGE, sources=valid_sources, grounded=True, abstained=False)

    source_payload = [source.model_dump(mode="json") for source in valid_sources]
    request = (
        f"Question : {prompt}\n\nContexte documentaire :\n{usable_context}\n\n"
        "Sources autorisées (reprends-les dans le champ sources sans en inventer) :\n"
        f"{json.dumps(source_payload, ensure_ascii=False)}"
    )
    generated = _result_output(_get_agent().run_sync(request))
    # The retrieved records, not model-generated citations, are authoritative.
    answer_text = generated.answer.strip() or ABSTENTION_MESSAGE
    return RAGAnswer(answer=answer_text, sources=valid_sources, grounded=True, abstained=False,
                     confidence=generated.confidence)
