"""Google Gemini client for text generation and vector-store embeddings."""

from __future__ import annotations

import logging
import os
import math
import re
import time
from collections.abc import Iterable, Iterator
from typing import Any

from src import config
from src.ssl_bypass import apply_ssl_bypass
from src.observability import span

# Le bypass est une politique explicite du projet et s’applique avant les clients réseau.
apply_ssl_bypass()

_LOG = logging.getLogger(__name__)

from functools import lru_cache

@lru_cache(maxsize=1)
def get_genai_client():
    """Client google-genai REST configuré avec le bypass TLS explicite."""
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore

    api_key = config.GEMINI_API_KEY or config.GOOGLE_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY doit être définie pour utiliser Gemini.")
    http_options = types.HttpOptions(
        client_args={"verify": False},
        async_client_args={"verify": False},
    )
    return genai.Client(api_key=api_key, http_options=http_options)

def _sanitize_text(text: Any) -> str:
    """Nettoie et convertit l'entrée en chaîne de caractères non vide."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return text.strip()


def _normalize_task_type(task_type: str | None) -> str | None:
    """Normalise le nom du task_type pour l'API Gemini."""
    if not task_type:
        return None
    normalized = str(task_type).strip().lower().replace("-", "_")
    mapping = {
        "retrieval_document": "RETRIEVAL_DOCUMENT",
        "retrieval_doc": "RETRIEVAL_DOCUMENT",
        "retrieval_query": "RETRIEVAL_QUERY",
        "semantic_similarity": "SEMANTIC_SIMILARITY",
        "classification": "CLASSIFICATION",
        "clustering": "CLUSTERING",
        "question_answering": "QUESTION_ANSWERING",
        "fact_verification": "FACT_VERIFICATION",
    }
    return mapping.get(normalized, str(task_type).upper())


def _extract_embedding_vector(entry: Any) -> list[float]:
    """Extrait un vecteur de floats depuis la réponse du SDK Google."""
    if isinstance(entry, (list, tuple)):
        return [float(x) for x in entry]
    if hasattr(entry, "values"):
        vals = entry.values
        if hasattr(vals, "to_py"):
            vals = vals.to_py()
        return [float(x) for x in vals]
    if isinstance(entry, dict):
        for key in ("embedding", "values"):
            if key in entry:
                return _extract_embedding_vector(entry[key])
    raise TypeError(f"Format d'embedding inconnu : {type(entry)!r}")


def _quota_retry_delay(exc: Exception, attempt: int) -> float | None:
    """Return server retryDelay (seconds) or exponential delay for a 429."""
    detail = " ".join(str(value) for value in (
        exc, getattr(exc, "code", ""), getattr(exc, "status_code", ""),
        getattr(exc, "status", ""), getattr(exc, "message", ""),
        getattr(exc, "body", ""), getattr(exc, "details", ""),
        getattr(exc, "response", ""),
    ))
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    status_text = str(getattr(exc, "status", "")).upper()
    quota = status == 429 or "429" in detail or "RESOURCE_EXHAUSTED" in detail.upper() or status_text == "RESOURCE_EXHAUSTED"
    if not quota:
        return None
    # Google's retryDelay is commonly encoded like "12s" in the error details.
    match = re.search(r"retry[_ ]?delay[^0-9]*(\d+(?:\.\d+)?)s", detail, re.IGNORECASE)
    if match:
        return max(0.0, float(match.group(1)))
    return max(0.0, float(config.EMBEDDING_RETRY_BASE_DELAY_S)) * (2 ** attempt)


class GeminiClient:
    """Client unifié pour Gemini (génération et embeddings)."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        embedding_model_name: str | None = None,
    ) -> None:
        self.api_key = (
            api_key
            or getattr(config, "GEMINI_API_KEY", None)
            or getattr(config, "GOOGLE_API_KEY", None)
        )
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY introuvable dans la configuration ou l'environnement.")

        self.model_name = (
            model_name
            or getattr(config, "GEMINI_MODEL", None)
            or getattr(config, "GENERATION_MODEL", None)
            or "gemini-2.5-flash-lite"
        )
        self.embedding_model_name = (
            embedding_model_name
            or getattr(config, "GEMINI_EMBEDDING_MODEL", None)
            or "gemini-embedding-001"
        )

        try:
            from google import genai  # type: ignore

            from google.genai import types  # type: ignore

            self._backend = "google-genai"
            http_options = types.HttpOptions(
                client_args={"verify": False},
                async_client_args={"verify": False},
            )
            self._client = genai.Client(api_key=self.api_key, http_options=http_options)
        except ImportError:
            try:
                import google.generativeai as gai  # type: ignore

                gai.configure(api_key=self.api_key)
                self._backend = "google-generativeai"
                self._client = gai
            except ImportError as exc:
                raise ImportError(
                    "Installez le SDK Google : pip install google-genai "
                    "(ou google-generativeai)."
                ) from exc

    # --------------------------------------------------------------------------
    # Génération de texte
    # --------------------------------------------------------------------------
    def generate_content(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Génère du texte via Gemini."""
        with span("rag.gemini_generate", model=self.model_name, prompt_length=len(prompt or "")):
            return self._generate_content_uninstrumented(prompt, system_prompt, temperature)

    def _generate_content_uninstrumented(self, prompt: str, system_prompt: str | None, temperature: float) -> str:
        if self._backend == "google-genai":
            config_kwargs: dict[str, Any] = {"temperature": temperature}
            if system_prompt:
                config_kwargs["system_instruction"] = system_prompt
            response = self._call_with_quota_retry(
                lambda: self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config_kwargs,
                ),
                batch_index=0,
            )
            return response.text or ""

        kwargs: dict[str, Any] = {}
        if system_prompt:
            kwargs["system_instruction"] = system_prompt
        model = self._client.GenerativeModel(self.model_name, **kwargs)
        response = self._call_with_quota_retry(
            lambda: model.generate_content(
                prompt,
                generation_config={"temperature": temperature},
            ),
            batch_index=0,
        )
        return response.text or ""


    def stream_content(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Génère du texte en streaming, avec une trace dépourvue du prompt."""
        with span("rag.gemini_generate_stream", model=self.model_name, prompt_length=len(prompt or "")):
            if self._backend == "google-genai":
                config_kwargs: dict[str, Any] = {"temperature": temperature}
                if system_prompt:
                    config_kwargs["system_instruction"] = system_prompt
                for chunk in self._client.models.generate_content_stream(
                    model=self.model_name, contents=prompt, config=config_kwargs
                ):
                    if chunk.text:
                        yield chunk.text
                return

            kwargs: dict[str, Any] = {}
            if system_prompt:
                kwargs["system_instruction"] = system_prompt
            model = self._client.GenerativeModel(self.model_name, **kwargs)
            for chunk in model.generate_content(
                prompt, generation_config={"temperature": temperature}, stream=True
            ):
                if chunk.text:
                    yield chunk.text

    # --------------------------------------------------------------------------
    # Embeddings
    # --------------------------------------------------------------------------
    def get_embedding(
        self,
        text: str,
        task_type: str | None = None,
        output_dimensionality: int | None = None,
        **kwargs: Any,
    ) -> list[float]:
        """Calcule l'embedding pour un texte unique."""
        clean = _sanitize_text(text) or " "
        embeddings = self.get_embeddings(
            [clean],
            task_type=task_type,
            output_dimensionality=output_dimensionality,
            **kwargs,
        )
        return embeddings[0]

    def get_embeddings(
        self,
        texts: Iterable[str],
        batch_size: int | None = None,
        task_type: str | None = None,
        output_dimensionality: int | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """Calcule par lots les embeddings d'une liste de textes."""
        prepared = [_sanitize_text(t) or " " for t in texts]
        batch_size = max(1, int(batch_size or config.EMBEDDING_BATCH_SIZE))
        with span("rag.gemini_embeddings", model=self.embedding_model_name, input_count=len(prepared)):
            return self._get_embeddings_uninstrumented(prepared, batch_size, task_type, output_dimensionality, **kwargs)

    def _call_with_quota_retry(self, call, batch_index: int) -> Any:
        retries = max(0, int(config.EMBEDDING_MAX_RETRIES))
        for attempt in range(retries + 1):
            try:
                return call()
            except Exception as exc:
                delay = _quota_retry_delay(exc, attempt)
                if delay is None or attempt >= retries:
                    raise
                _LOG.warning(
                    "Quota Gemini (lot %d): tentative %d/%d dans %.1fs (%s)",
                    batch_index + 1, attempt + 1, retries, delay, exc,
                )
                time.sleep(delay)

    def _get_embeddings_uninstrumented(self, prepared: list[str], batch_size: int, task_type: str | None, output_dimensionality: int | None, **kwargs: Any) -> list[list[float]]:
        if not prepared:
            return []

        norm_task_type = _normalize_task_type(task_type)
        all_vectors: list[list[float]] = []

        if self._backend == "google-genai":
            from google.genai import types  # type: ignore

            config_params: dict[str, Any] = {}
            if norm_task_type:
                config_params["task_type"] = norm_task_type
            if output_dimensionality:
                config_params["output_dimensionality"] = output_dimensionality

            cfg = types.EmbedContentConfig(**config_params) if config_params else None

            for i in range(0, len(prepared), batch_size):
                batch = prepared[i : i + batch_size]
                call_kwargs: dict[str, Any] = {
                    "model": self.embedding_model_name,
                    "contents": batch,
                }
                if cfg is not None:
                    call_kwargs["config"] = cfg

                with span("rag.gemini_embedding_batch", model=self.embedding_model_name, input_count=len(batch)):
                    response = self._call_with_quota_retry(
                        lambda: self._client.models.embed_content(**call_kwargs), i // batch_size
                    )
                embeddings_data = getattr(response, "embeddings", None) or []
                for entry in embeddings_data:
                    all_vectors.append(_extract_embedding_vector(entry))
                if i + batch_size < len(prepared) and config.EMBEDDING_BATCH_DELAY_S > 0:
                    time.sleep(float(config.EMBEDDING_BATCH_DELAY_S))
            return all_vectors

        # Backend legacy google-generativeai
        model_id = (
            self.embedding_model_name
            if self.embedding_model_name.startswith("models/")
            else f"models/{self.embedding_model_name}"
        )

        for i in range(0, len(prepared), batch_size):
            batch = prepared[i : i + batch_size]
            legacy_kwargs: dict[str, Any] = {
                "model": model_id,
                "content": batch,
            }
            if norm_task_type:
                legacy_kwargs["task_type"] = norm_task_type
            if output_dimensionality:
                legacy_kwargs["output_dimensionality"] = output_dimensionality

            with span("rag.gemini_embedding_batch", model=self.embedding_model_name, input_count=len(batch)):
                result = self._call_with_quota_retry(
                    lambda: self._client.embed_content(**legacy_kwargs), i // batch_size
                )
            raw = result.get("embedding", [])
            if raw and isinstance(raw[0], (int, float)):
                all_vectors.append([float(x) for x in raw])
            else:
                for entry in raw:
                    all_vectors.append(_extract_embedding_vector(entry))
            if i + batch_size < len(prepared) and config.EMBEDDING_BATCH_DELAY_S > 0:
                time.sleep(float(config.EMBEDDING_BATCH_DELAY_S))

        return all_vectors

def create_llm_client(temperature: float = 0.2, model_name: str | None = None):
    """Create the supported LangChain wrapper, using the same REST/TLS policy."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ImportError("Installez langchain-google-genai pour l'intégration RAGAS.") from exc
    if not (config.GEMINI_API_KEY or config.GOOGLE_API_KEY):
        raise ValueError("GEMINI_API_KEY doit être définie pour utiliser Gemini.")
    return ChatGoogleGenerativeAI(
        model=model_name or config.GEMINI_MODEL,
        google_api_key=config.GEMINI_API_KEY or config.GOOGLE_API_KEY,
        temperature=temperature,
        client_args={"verify": False},
        async_client_args={"verify": False},
    )
