"""Google Gemini client for text generation and vector-store embeddings."""

from __future__ import annotations

import logging
import os
import math
import asyncio
import json
import re
import threading
import time
from collections import deque
from datetime import timedelta
from collections.abc import Iterable, Iterator
from typing import Any

from src import config
from src.ssl_bypass import disable_ssl_verification
from src.observability import span

# Le contournement SSL s'active avec DISABLE_SSL_VERIFY=true dans le .env
if config.DISABLE_SSL_VERIFY:
    disable_ssl_verification()

_LOG = logging.getLogger(__name__)

from functools import lru_cache

@lru_cache(maxsize=1)
def get_genai_client():
    """Client google-genai configuré proprement, avec options TLS du projet si besoin."""
    from google import genai  # type: ignore
    api_key = config.GEMINI_API_KEY or config.GOOGLE_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY doit être définie pour utiliser Gemini.")
    options = None
    if getattr(config, "DISABLE_SSL_VERIFY", False):
        try:
            options = genai.types.HttpOptions(
                client_args={"verify": False},
                async_client_args={"verify": False},
            )
        except (AttributeError, TypeError):
            # Les versions SDK ne possédant pas ces options restent couvertes par
            # apply_ssl_bypass() déjà activé par le projet.
            options = None
    return genai.Client(api_key=api_key, http_options=options)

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
            or getattr(config, "EMBEDDING_MODEL", None)
            or "text-embedding-004"
        )

        try:
            from google import genai  # type: ignore

            self._backend = "google-genai"
            if self.api_key == (config.GEMINI_API_KEY or config.GOOGLE_API_KEY):
                self._client = get_genai_client()
            else:
                http_options = None
                if getattr(config, "DISABLE_SSL_VERIFY", False):
                    try:
                        http_options = genai.types.HttpOptions(
                            client_args={"verify": False}, async_client_args={"verify": False}
                        )
                    except (AttributeError, TypeError):
                        pass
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
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config_kwargs,
            )
            return response.text or ""

        kwargs: dict[str, Any] = {}
        if system_prompt:
            kwargs["system_instruction"] = system_prompt
        model = self._client.GenerativeModel(self.model_name, **kwargs)
        response = model.generate_content(
            prompt,
            generation_config={"temperature": temperature},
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
        batch_size: int = 16,
        task_type: str | None = None,
        output_dimensionality: int | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """Calcule par lots les embeddings d'une liste de textes."""
        prepared = [_sanitize_text(t) or " " for t in texts]
        with span("rag.gemini_embeddings", model=self.embedding_model_name, input_count=len(prepared)):
            return self._get_embeddings_uninstrumented(prepared, batch_size, task_type, output_dimensionality, **kwargs)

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
                    response = self._client.models.embed_content(**call_kwargs)
                embeddings_data = getattr(response, "embeddings", None) or []
                for entry in embeddings_data:
                    all_vectors.append(_extract_embedding_vector(entry))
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
                result = self._client.embed_content(**legacy_kwargs)
            raw = result.get("embedding", [])
            if raw and isinstance(raw[0], (int, float)):
                all_vectors.append([float(x) for x in raw])
            else:
                for entry in raw:
                    all_vectors.append(_extract_embedding_vector(entry))

        return all_vectors

def create_gemini_client(model_name: str | None = None) -> GeminiClient:
    """Create the native Gemini client used by Streamlit streaming and RAG.

    Unlike ``create_llm_client``, this factory does not import the LangChain
    Google integration and returns an object that implements ``stream_content``.
    """
    return GeminiClient(model_name=model_name)


class _JudgeRateLimiter:
    """Limiteur partagé et sûr entre threads et tâches asyncio pour les appels juge."""

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, int(rpm))
        self._interval = 60.0 / self.rpm
        self._next_allowed = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        # Réservations monotones évitent aussi les rafales quand plusieurs workers
        # du RAGAS demandent simultanément un passage.
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_allowed)
            self._next_allowed = slot + self._interval
        delay = slot - now
        if delay > 0:
            time.sleep(delay)

    async def acquire_async(self) -> None:
        # Le sommeil du limiteur ne bloque jamais la boucle async de RAGAS.
        await asyncio.to_thread(self.acquire)


_JUDGE_LIMITER: _JudgeRateLimiter | None = None
_JUDGE_LIMITER_RPM: int | None = None
_JUDGE_LIMITER_LOCK = threading.Lock()


def get_shared_rate_limiter() -> _JudgeRateLimiter:
    """Retourne le limiteur commun aux générations et aux évaluations du juge."""
    global _JUDGE_LIMITER, _JUDGE_LIMITER_RPM
    rpm = max(1, int(os.getenv("RAG_JUDGE_RPM", "8")))
    with _JUDGE_LIMITER_LOCK:
        if _JUDGE_LIMITER is None or _JUDGE_LIMITER_RPM != rpm:
            _JUDGE_LIMITER = _JudgeRateLimiter(rpm)
            _JUDGE_LIMITER_RPM = rpm
        return _JUDGE_LIMITER


# Nom interne conservé pour le chemin d'appel juge.
def _judge_limiter() -> _JudgeRateLimiter:
    return get_shared_rate_limiter()


def _retry_delay_seconds(exc: Exception, attempt: int) -> float | None:
    """Retourne le délai indiqué par Google pour un 429, sinon un repli exponentiel."""
    details: list[Any] = [exc]
    for name in ("code", "status", "status_code", "message", "details", "body", "response"):
        value = getattr(exc, name, None)
        if value is not None:
            details.append(value)
            if isinstance(value, (list, tuple)):
                details.extend(value)
    text_parts: list[str] = []
    for item in details:
        text_parts.append(str(item))
        for name in ("retry_delay", "retryDelay", "delay"):
            delay = getattr(item, name, None)
            if delay is not None:
                text_parts.append(str(delay))
        if isinstance(item, dict):
            for name in ("retry_delay", "retryDelay", "delay"):
                if item.get(name) is not None:
                    text_parts.append(str(item[name]))
    detail = " ".join(text_parts)
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status != 429 and "429" not in detail and "RESOURCE_EXHAUSTED" not in detail.upper():
        return None
    # retryDelay SDK struct/str, JSON (`52s`) ou texte du message Google.
    for item in details:
        for value in (getattr(item, "retry_delay", None), getattr(item, "retryDelay", None)):
            if value is not None:
                if isinstance(value, (int, float)):
                    return max(0.0, float(value))
                if isinstance(value, timedelta):
                    return max(0.0, value.total_seconds())
                match = re.search(r"(\d+(?:\.\d+)?)", str(value))
                if match:
                    return max(0.0, float(match.group(1)))
        if isinstance(item, dict):
            value = item.get("retryDelay", item.get("retry_delay"))
            if isinstance(value, (int, float)):
                return max(0.0, float(value))
            if isinstance(value, timedelta):
                return max(0.0, value.total_seconds())
            if value is not None:
                match = re.search(r"(\d+(?:\.\d+)?)", str(value))
                if match:
                    return max(0.0, float(match.group(1)))
    patterns = (
        r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s?"',
        r"retry[_ ]?delay[^0-9]*(\d+(?:\.\d+)?)\s*s?",
        r"retry in\s+(\d+(?:\.\d+)?)\s*s",
    )
    for pattern in patterns:
        match = re.search(pattern, detail, re.IGNORECASE)
        if match:
            return max(0.0, float(match.group(1)))
    return min(60.0, 2.0 ** attempt)


def _judge_call_sync(operation: Any) -> Any:
    """Limite tous les essais et reprend uniquement les erreurs de quota."""
    retries = max(0, int(os.getenv("RAG_JUDGE_MAX_RETRIES", "3")))
    for attempt in range(retries + 1):
        _judge_limiter().acquire()
        try:
            return operation()
        except Exception as exc:
            delay = _retry_delay_seconds(exc, attempt)
            if delay is None or attempt >= retries:
                raise
            _LOG.warning("Quota juge atteint; nouvel essai dans %.1f s.", delay)
            time.sleep(delay)
    raise RuntimeError("État de reprise du juge inaccessible.")


async def _judge_call_async(operation: Any) -> Any:
    """Version asynchrone, compatible avec les appels awaités de RAGAS."""
    retries = max(0, int(os.getenv("RAG_JUDGE_MAX_RETRIES", "3")))
    for attempt in range(retries + 1):
        await _judge_limiter().acquire_async()
        try:
            return await operation()
        except Exception as exc:
            delay = _retry_delay_seconds(exc, attempt)
            if delay is None or attempt >= retries:
                raise
            _LOG.warning("Quota juge atteint; nouvel essai dans %.1f s.", delay)
            await asyncio.sleep(delay)
    raise RuntimeError("État de reprise du juge inaccessible.")


def create_llm_client(
    temperature: float = 0.2,
    model_name: str | None = None,
):
    """Construit un juge LangChain natif dont le chemin `ainvoke` est réellement async.

    Le client synchronisé google-genai transmis à ChatGoogleGenerativeAI auparavant
    contournait la couche asynchrone attendue par LangChain/RAGAS. Ce modèle utilise
    directement `client.aio.models.generate_content` et ne dépend pas de
    langchain-google-genai.
    """
    if not (config.GEMINI_API_KEY or config.GOOGLE_API_KEY):
        raise ValueError("GEMINI_API_KEY doit être définie pour utiliser Gemini.")
    try:
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage, BaseMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from pydantic import PrivateAttr
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "Le juge RAGAS nécessite langchain-core et google-genai; installez les dépendances du projet."
        ) from exc

    key = config.GEMINI_API_KEY or config.GOOGLE_API_KEY
    model_id = model_name or config.GEMINI_JUDGE_MODEL or config.GEMINI_MODEL
    try:
        client = get_genai_client()
    except Exception:
        # Permet les versions google-genai sans transport legacy; HTTP est configuré
        # avec TLS suivant le contournement explicite du projet.
        http_options = None
        if getattr(config, "DISABLE_SSL_VERIFY", False):
            try:
                http_options = genai.types.HttpOptions(
                    client_args={"verify": False}, async_client_args={"verify": False}
                )
            except (AttributeError, TypeError):
                http_options = None
        client = genai.Client(api_key=key, http_options=http_options)

    class GeminiAsyncJudge(BaseChatModel):
        """Adaptateur Google GenAI asynchrone pour LangChain et RAGAS."""

        model_name: str
        temperature: float
        _client: Any = PrivateAttr()

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._client = client

        @property
        def _llm_type(self) -> str:
            return "sportsee-google-genai-async"

        @property
        def _identifying_params(self) -> dict[str, Any]:
            return {"model_name": self.model_name, "temperature": self.temperature}

        @staticmethod
        def _contents(messages: list[BaseMessage]) -> tuple[str | None, list[Any]]:
            system_chunks: list[str] = []
            contents: list[Any] = []
            for message in messages:
                text = message.content
                if not isinstance(text, str):
                    text = " ".join(
                        str(part.get("text", "")) if isinstance(part, dict) else str(part)
                        for part in text
                    )
                if not text:
                    continue
                role = getattr(message, "type", "human")
                if role == "system":
                    system_chunks.append(text)
                    continue
                contents.append(genai.types.Content(
                    role="model" if role == "ai" else "user",
                    parts=[genai.types.Part.from_text(text=text)],
                ))
            return ("\n\n".join(system_chunks) or None), contents

        @staticmethod
        def _text(response: Any) -> str:
            text = getattr(response, "text", None)
            if text is None:
                raise ValueError("Gemini n’a retourné aucun texte au juge RAGAS.")
            return str(text)

        def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                      run_manager: Any = None, **kwargs: Any) -> ChatResult:
            system, contents = self._contents(messages)
            cfg: dict[str, Any] = {"temperature": self.temperature}
            if system:
                cfg["system_instruction"] = system
            response = _judge_call_sync(lambda: self._client.models.generate_content(
                model=self.model_name, contents=contents, config=cfg
            ))
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._text(response)))])

        async def _agenerate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                             run_manager: Any = None, **kwargs: Any) -> ChatResult:
            system, contents = self._contents(messages)
            cfg: dict[str, Any] = {"temperature": self.temperature}
            if system:
                cfg["system_instruction"] = system
            # Le SDK expose explicitement l’API async; le retour est awaité ici.
            response = await _judge_call_async(lambda: self._client.aio.models.generate_content(
                model=self.model_name, contents=contents, config=cfg
            ))
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._text(response)))])

    return GeminiAsyncJudge(model_name=model_id, temperature=float(temperature))
