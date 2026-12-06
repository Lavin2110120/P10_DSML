"""Évalue le RAG SportSee avec RAGAS, reprise sur cache et débit contrôlé."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Iterable, TypedDict

import pandas as pd

from src import config
from src.llm import embeddings as project_embeddings
from src.llm.gemini_client import GeminiClient, create_llm_client, get_shared_rate_limiter
from src.observability import log_event, span
from src.rag.vector_store import VectorStoreManager
from src.ssl_bypass import apply_ssl_bypass

apply_ssl_bypass()
_LOG = logging.getLogger(__name__)
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
OUTPUT_COLUMNS = [
    "status", "error", "category", "question", "answer", "contexts", "reference",
    "route_used", "sql_generated", "sql_error",
    *METRICS,
]


class GeneratedAnswer(TypedDict):
    """Forme normalisée conservée dans le cache et dans les exports."""

    answer: str
    sources: list[str]


class SlidingWindowRateLimiter:
    """Limiteur thread-safe de requêtes par fenêtre glissante et par modèle."""

    def __init__(
        self,
        requests_per_minute: int = 10,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("La limite de requêtes par minute doit être positive.")
        self.rpm = requests_per_minute
        self.window = window_seconds
        self.clock = clock
        self.sleep = sleep
        self._calls: Deque[float] = deque()

    def acquire(self) -> None:
        while True:
            now = self.clock()
            while self._calls and now - self._calls[0] >= self.window:
                self._calls.popleft()
            if len(self._calls) < self.rpm:
                self._calls.append(now)
                return
            self.sleep(max(0.0, self.window - (now - self._calls[0])) + 0.001)


def _safe_error(exc: Exception) -> str:
    """Formate une erreur en masquant les clés connues et les tokens Google."""
    message = str(exc)
    for secret in (getattr(config, "GEMINI_API_KEY", None), getattr(config, "GOOGLE_API_KEY", None)):
        if secret:
            message = message.replace(str(secret), "[MASQUÉ]")
    message = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[CLÉ GOOGLE MASQUÉE]", message)
    return f"{type(exc).__name__}: {message[:1000]}"


def _retry_delay(exc: Exception, attempt: int, base_delay: float) -> float | None:
    """Calcule un délai de reprise pour les erreurs de quota 429 et les indisponibilités 503."""
    detail = " ".join(
        str(value)
        for value in (
            exc,
            getattr(exc, "code", ""),
            getattr(exc, "status_code", ""),
            getattr(exc, "status", ""),
            getattr(exc, "message", ""),
            getattr(exc, "body", ""),
            getattr(exc, "details", ""),
            getattr(exc, "response", ""),
        )
    )
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    is_quota = (
        status == 429
        or "429" in detail
        or "RESOURCE_EXHAUSTED" in detail.upper()
        or str(getattr(exc, "status", "")).upper() == "RESOURCE_EXHAUSTED"
    )
    if is_quota:
        match = re.search(r"retry[_ ]?delay[^0-9]*(\d+(?:\.\d+)?)\s*s", detail, re.I)
        if match:
            return max(float(match.group(1)), 0.0)
        return max(base_delay, 0.0) * (2**attempt)

    is_unavailable = (
        status == 503
        or "503" in detail
        or "UNAVAILABLE" in detail.upper()
        or "SERVICE UNAVAILABLE" in detail.upper()
    )
    if is_unavailable:
        return min(5.0 * (2**attempt), 30.0)
    return None


def call_with_retry(
    operation: Callable[[], Any],
    limiter: SlidingWindowRateLimiter,
    retries: int = 3,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Exécute un appel limité, avec reprises exponentielles sur 429 et 503 transitoires."""
    for attempt in range(retries + 1):
        limiter.acquire()
        try:
            return operation()
        except Exception as exc:
            delay = _retry_delay(exc, attempt, base_delay)
            if delay is None or attempt >= retries:
                raise
            _LOG.warning(
                "Erreur transitoire/quota; nouvelle tentative %d/%d dans %.1f s.",
                attempt + 1,
                retries,
                delay,
            )
            sleep(delay)
    raise RuntimeError("État de reprise inaccessible.")


def load_qa_dataset(path: Path | str | None = None) -> list[dict[str, str]]:
    """Lit toutes les lignes valides et conserve catégorie et référence."""
    source = Path(path) if path is not None else Path(config.QUESTIONS_FILE)
    if not source.is_file():
        raise FileNotFoundError(f"Fichier de questions introuvable : {source}")
    frame = pd.read_csv(source)
    if "question" not in frame.columns:
        raise ValueError(f"Colonne 'question' manquante dans {source}")
    reference_col = next(
        (col for col in ("ground_truth_expected", "ground_truth", "reference") if col in frame),
        None,
    )
    category_col = next((col for col in ("category", "catégorie", "categorie") if col in frame), None)
    rows: list[dict[str, str]] = []
    for row_number, (_, row) in enumerate(frame.iterrows()):
        question_value = row.get("question")
        question = "" if pd.isna(question_value) else str(question_value).strip()
        if not question:
            _LOG.warning("Ligne %d conservée avec une erreur : question vide.", row_number + 2)
        ref = row.get(reference_col, "") if reference_col else ""
        category = row.get(category_col, "non_classé") if category_col else "non_classé"
        rows.append(
            {
                "question": question,
                "reference": "" if pd.isna(ref) else str(ref).strip(),
                "category": "non_classé" if pd.isna(category) else str(category).strip(),
            }
        )
    return rows


def _read_cache(path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cached
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if isinstance(item, dict) and item.get("key") and item.get("status") == "ok":
                        cached[str(item["key"])] = item
                except (json.JSONDecodeError, TypeError):
                    _LOG.warning("Une ligne illisible du cache a été ignorée.")
    except OSError as exc:
        _LOG.warning("Cache illisible (%s); une nouvelle génération sera tentée.", type(exc).__name__)
    return cached


def _write_cache(path: Path, cache: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for item in cache.values():
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _cache_key(question: str, category: str, reference: str, *, mode: str = "rag", database: Path | str | None = None) -> str:
    material = "\0".join(
        (
            str(getattr(config, "GEMINI_MODEL", "")),
            str(getattr(config, "GEMINI_JUDGE_MODEL", "")),
            str(getattr(config, "EMBEDDING_PROVIDER", "")),
            project_embeddings.get_embedding_model_name(),
            question,
            category,
            reference,
            *( (mode, str(database) if database is not None else "") if mode != "rag" else () ),
        )
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _new_typed_agent(model_name: str) -> Any:
    """Crée un agent Pydantic AI Google, en respectant la clé et la politique TLS."""
    from pydantic import BaseModel, Field
    from pydantic_ai import Agent

    class RAGAnswer(BaseModel):
        answer: str = Field(min_length=1, description="Réponse française fondée sur le contexte")
        sources: list[str] = Field(default_factory=list, description="Extraits de contexte utilisés")

    api_key = getattr(config, "GEMINI_API_KEY", None) or getattr(config, "GOOGLE_API_KEY", None)
    if api_key:
        os.environ["GOOGLE_API_KEY"] = str(api_key)

    system_prompt = (
        "Réponds en français, uniquement d'après les contextes. N'invente aucun fait. "
        "Retourne une réponse concise et les extraits exacts utilisés dans sources."
    )
    # Les versions récentes utilisent GoogleModel/GoogleProvider et l'identifiant
    # fournisseur `google` (pas l'ancien `google-gla`). Le client dédié assure le
    # respect de DISABLE_SSL_VERIFY même avec le transport httpx2 de google-genai.
    try:
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.providers.google import GoogleProvider

        provider_kwargs: dict[str, Any] = {"api_key": api_key} if api_key else {}
        if getattr(config, "DISABLE_SSL_VERIFY", False):
            import httpx2

            provider_kwargs["http_client"] = httpx2.AsyncClient(
                verify=False,
                timeout=httpx2.Timeout(1200.0, connect=5.0),
            )
        provider = GoogleProvider(**provider_kwargs)
        model = GoogleModel(model_name, provider=provider)
        return Agent(model, output_type=RAGAnswer, system_prompt=system_prompt)
    except Exception as exc:
        _LOG.warning(
            "Initialisation explicite GoogleModel/GoogleProvider impossible (%s); "
            "essai avec le fournisseur google standard.",
            type(exc).__name__,
        )
        return Agent(
            f"google:{model_name}",
            output_type=RAGAnswer,
            system_prompt=system_prompt,
        )



_STATISTICAL_RE = re.compile(
    r"\b(?:combien|nombre|total|moyenne|maximum|minimum|meilleur(?:e|es|s)?|"
    r"plus de|moins de|points?|rebonds?|passes?(?: décisives?)?|matchs?|"
    r"victoires?|statistiques?|stats?|classement|top(?:\s*\d+)?|pourcentage|"
    r"score|moyenne|somme|taux|efficacité|quantité|combien de)\b|"
    r"(?<!\w)(?:3p\s*%|rts|ts\s*%|ast|blk|stl|tov|pts|reb|gp|3pa)(?!\w)|"
    r"\b\d+\s*(?:points?|pts|rebonds?|reb|matchs?|victoires?)\b|"
    r"\b(?:saison\s+\d{4}\s*[-–/]\s*\d{2,4})\b",
    re.IGNORECASE,
)
_QUALITATIVE_RE = re.compile(
    r"\b(?:pourquoi|comment|analyse|explique|expliquer|avis|opinion|"
    r"narratif|narrative|contexte|discussion|forum|raisons?|compare|comparer|"
    r"interpr(?:ète|eter|étation)|impact|évolution|critique|nuance|conséquence|"
    r"étonnant|faiblesse|plafond|besoin|besoins|décrit|décrivent|marqué|"
    r"impressionné|impressionnante|impressionnant)\b",
    re.IGNORECASE,
)


def classify_route(question: str, category: str = "", mode: str = "hybrid") -> str:
    """Choisit sql/rag/hybrid à partir de l'intention, des indices statistiques et de la catégorie."""
    selected_mode = str(mode or "hybrid").casefold()
    if selected_mode not in {"rag", "sql", "hybrid"}:
        raise ValueError("mode doit être 'rag', 'sql' ou 'hybrid'.")
    if selected_mode == "rag":
        return "rag"
    if selected_mode == "sql":
        return "sql"
    normalized_category = re.sub(r"[^a-zà-ÿ]+", "_", str(category).casefold()).strip("_")
    if normalized_category in {"hybride", "hybrid", "mixte", "mixed", "numerique_et_narratif"} or any(
        token in normalized_category for token in ("hybr", "mixte", "mixed")
    ):
        return "hybrid"
    if normalized_category in {"numerique", "numeric", "statistique", "statistiques", "sql", "hors_périmètre_numérique"} or "hors_périmètre" in normalized_category:
        return "sql"
    statistical = bool(_STATISTICAL_RE.search(question or ""))
    qualitative = bool(_QUALITATIVE_RE.search(question or ""))
    if statistical and qualitative:
        return "hybrid"
    return "sql" if statistical else "rag"

def format_sql_context(sql: str, rows: Any, error: str | None = None) -> str:
    """Sérialise lisiblement la requête et ses résultats pour les contextes RAGAS."""
    payload = json.dumps(rows or [], ensure_ascii=False, default=str, sort_keys=True)
    text = f"SQL exécuté : {sql or '(requête non disponible)'}\nLignes retournées : {payload}"
    if error:
        text += f"\nErreur SQL : {error}"
    return text


def _load_sql_agent(database: Path | str | None) -> Any:
    """Importe l'agent SQL seulement si un échantillon doit réellement utiliser SQL."""
    try:
        from database.sql_tool import NBASQLAgent
    except ImportError:
        try:
            from sql_tool import NBASQLAgent
        except ImportError:
            from src.database.sql_tool import NBASQLAgent
    return NBASQLAgent(engine=database)


def _execute_sql(question: str, agent: Any) -> dict[str, Any]:
    """Adapte l'API NBASQLAgent.ask et les versions exportant run_sql_query."""
    runner = getattr(agent, "run_sql_query", None)
    if callable(runner):
        result = runner(question)
    else:
        asker = getattr(agent, "ask", None)
        if not callable(asker):
            raise TypeError("L'agent SQL ne fournit ni run_sql_query ni ask.")
        result = asker(question)
    if not isinstance(result, dict):
        raise TypeError("La réponse SQL doit être un dictionnaire.")
    rows = result.get("rows") or []
    error = result.get("error")
    sql = result.get("sql_generated") or result.get("sql") or ""
    return {"sql": str(sql), "rows": rows, "error": str(error) if error else None,
            "answer": str(result.get("answer") or "")}


def _load_summary(source: Any) -> dict[str, Any]:
    """Normalise un résumé JSON ou une liste de lignes de scores."""
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8") as stream:
            source = json.load(stream)
    if isinstance(source, dict) and "overall" in source:
        return source
    rows = source if isinstance(source, list) else source.get("records", []) if isinstance(source, dict) else []
    def average(items: list[dict[str, Any]]) -> dict[str, float | None]:
        result: dict[str, float | None] = {}
        for metric in METRICS:
            values = pd.to_numeric(pd.Series([item.get(metric) for item in items]), errors="coerce").dropna()
            result[metric] = float(values.mean()) if len(values) else None
        return result
    return {"overall": average(rows), "categories": {
        str(category): average([row for row in rows if str(row.get("category", "non_classé")) == str(category)])
        for category in dict.fromkeys(str(row.get("category", "non_classé")) for row in rows)
    }}


def compare_summaries(baseline: Any, current: Any) -> dict[str, Any]:
    """Retourne les deltas (courant - baseline) par métrique et catégorie."""
    before, after = _load_summary(baseline), _load_summary(current)
    def deltas(old: dict[str, Any], new: dict[str, Any]) -> dict[str, float | None]:
        result = {}
        for metric in METRICS:
            a, b = old.get(metric), new.get(metric)
            result[metric] = float(b) - float(a) if a is not None and b is not None else None
        return result
    old_categories, new_categories = before.get("categories", {}), after.get("categories", {})
    return {"baseline": before, "current": after,
            "overall_delta": deltas(before.get("overall", {}), after.get("overall", {})),
            "category_deltas": {
                category: deltas(old_categories.get(category, {}), new_categories.get(category, {}))
                for category in sorted(set(old_categories) | set(new_categories))
            }}


def _write_comparison(path: Path, frame: pd.DataFrame, baseline: Path) -> tuple[Path, Path]:
    current_summary = _load_summary(frame.to_dict(orient="records"))
    comparison = compare_summaries(baseline, current_summary)
    json_path = path.with_name(path.stem + ".comparison.json")
    markdown_path = path.with_name(path.stem + ".comparison.md")
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Comparaison avant / après", "", "Delta = score courant − score baseline.", "",
             "## Global", "", "| Métrique | Delta |", "|---|---:|"]
    lines += [f"| {metric} | {comparison['overall_delta'][metric] if comparison['overall_delta'][metric] is not None else 'N/A'} |" for metric in METRICS]
    for category, values in comparison["category_deltas"].items():
        lines += ["", f"## {category}", "", "| Métrique | Delta |", "|---|---:|"]
        lines += [f"| {metric} | {values[metric] if values[metric] is not None else 'N/A'} |" for metric in METRICS]
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path

def _generate_answer(
    question: str,
    contexts: list[str],
    model_name: str,
    llm: Any,
    agent: Any | None,
    limiter: SlidingWindowRateLimiter,
    retries: int,
    base_delay: float,
) -> GeneratedAnswer:
    context_block = "\n\n---\n\n".join(contexts)
    prompt = f"Question : {question}\n\nContexte :\n{context_block}"
    if agent is not None:
        result = call_with_retry(
            lambda: agent.run_sync(prompt), limiter, retries, base_delay
        )
        output = result.output
        return {"answer": str(output.answer).strip(), "sources": list(output.sources)}
    raw = call_with_retry(
        lambda: llm.generate_content(
            prompt,
            system_prompt=(
                "Réponds en français, uniquement d'après le contexte. "
                "N'invente aucun fait et reste concis."
            ),
            temperature=0.0,
        ),
        limiter,
        retries,
        base_delay,
    )
    return {"answer": str(raw or "").strip(), "sources": contexts}


def build_ragas_dataset(
    qa: list[dict[str, str]],
    reuse_cache: bool = False,
    *,
    store: Any | None = None,
    llm: Any | None = None,
    agent: Any | None = None,
    limiter: SlidingWindowRateLimiter | None = None,
    cache_path: Path | None = None,
    mode: str = "rag",
    database: Path | str | None = None,
    sql_agent: Any | None = None,
) -> list[dict[str, Any]]:
    """Produit une ligne par question; les erreurs restent présentes dans le résultat."""
    path = cache_path or Path(config.ANSWERS_CACHE_FILE)
    cache = _read_cache(path) if reuse_cache else {}
    retrieval_store = store if store is not None else VectorStoreManager()
    if hasattr(retrieval_store, "load"):
        retrieval_store.load()
    model_name = str(getattr(config, "GEMINI_MODEL", "gemini-2.5-flash-lite"))
    answer_model = llm if llm is not None else GeminiClient(model_name=model_name)
    rate_limiter = limiter or get_shared_rate_limiter()
    retries = max(0, int(os.getenv("RAG_EVAL_MAX_RETRIES", "3")))
    base_delay = max(0.0, float(os.getenv("RAG_EVAL_RETRY_BASE_DELAY_S", "2")))
    use_pydantic = os.getenv("RAG_EVAL_PYDANTIC_AI", "1").strip().lower() not in {"0", "false", "no"}
    active_agent = agent
    if active_agent is None and use_pydantic:
        try:
            active_agent = _new_typed_agent(model_name)
            _LOG.info("Génération typée activée avec Pydantic AI.")
        except Exception as exc:
            _LOG.warning(
                "Création de l’agent Pydantic AI impossible (%s); "
                "repli vers GeminiClient.generate_content pour toutes les questions.",
                type(exc).__name__,
            )
            active_agent = None

    output: list[dict[str, Any]] = []
    for item in qa:
        question = item["question"]
        reference = item.get("reference", item.get("ground_truth", "")) or ""
        category = item.get("category", "non_classé") or "non_classé"
        key = _cache_key(question, category, reference, mode=mode, database=database)
        row: dict[str, Any] = {
            "key": key,
            "status": "error",
            "error": "",
            "category": category,
            "question": question,
            "answer": "",
            "contexts": [],
            "reference": reference,
            "route_used": "rag",
            "sql_generated": "",
            "sql_error": "",
        }
        if not question.strip():
            row["error"] = "ValueError: question vide dans le fichier source."
            output.append(row)
            continue
        if key in cache:
            saved = cache[key]
            row.update(
                status="ok",
                answer=str(saved.get("answer", "")),
                contexts=list(saved.get("contexts", [])),
                route_used=str(saved.get("route_used", "rag")),
                sql_generated=str(saved.get("sql_generated", "")),
                sql_error=str(saved.get("sql_error", "")),
            )
            output.append(row)
            continue
        try:
            requested_route = classify_route(question, category, mode)
            route_used = requested_route
            sql_context = ""
            sql_result: dict[str, Any] | None = None
            if requested_route in {"sql", "hybrid"}:
                try:
                    active_sql_agent = sql_agent if sql_agent is not None else _load_sql_agent(database)
                    sql_result = _execute_sql(question, active_sql_agent)
                    row["sql_generated"] = sql_result["sql"]
                    row["sql_error"] = sql_result["error"] or ""
                    sql_context = format_sql_context(sql_result["sql"], sql_result["rows"], sql_result["error"])
                    if sql_result["error"] or not sql_result["rows"]:
                        route_used = "sql_fallback_rag"
                except Exception as sql_exc:
                    row["sql_error"] = _safe_error(sql_exc)
                    sql_context = format_sql_context("", [], row["sql_error"])
                    route_used = "sql_fallback_rag"
            needs_rag = requested_route in {"rag", "hybrid"} or route_used == "sql_fallback_rag"
            rag_contexts: list[str] = []
            with span("rag.evaluate_retrieve_answer", question_length=len(question), route=requested_route):
                if needs_rag:
                    retrieved = retrieval_store.search(question, top_k=int(config.SEARCH_K))
                    rag_contexts = [
                        str(doc.get("text") or doc.get("content") or doc.get("page_content") or "")
                        for doc in retrieved
                    ]
                    rag_contexts = [context for context in rag_contexts if context.strip()]
                if requested_route == "sql" and route_used == "sql":
                    contexts = [sql_context]
                    sql_answer = sql_result.get("answer", "") if sql_result else ""
                    answer = sql_answer or (
                        f"Résultat SQL : {json.dumps(sql_result['rows'], ensure_ascii=False, default=str)}"
                        if sql_result else ""
                    )
                    generated = {"answer": answer, "sources": contexts}
                else:
                    include_sql_context = bool(sql_context) and (
                        requested_route == "hybrid" or route_used == "sql_fallback_rag"
                    )
                    contexts = ([sql_context] if include_sql_context else []) + rag_contexts
                    generated = _generate_answer(
                        question, contexts, model_name, answer_model, active_agent,
                        rate_limiter, retries, base_delay,
                    )
            if not generated["answer"]:
                raise ValueError("Le modèle a retourné une réponse vide.")
            row.update(status="ok", answer=generated["answer"], contexts=contexts, route_used=route_used)
            cache[key] = {"key": key, "status": "ok", "answer": row["answer"], "contexts": contexts,
                          "route_used": route_used, "sql_generated": row["sql_generated"], "sql_error": row["sql_error"]}
            _write_cache(path, cache)
        except Exception as exc:
            row["error"] = _safe_error(exc)
            _LOG.warning("Échec question %d/%d : %s", len(output) + 1, len(qa), _safe_error(exc))
        output.append(row)
    return output


def _ragas_embeddings() -> Any:
    """Expose les embeddings du projet à RAGAS via l'interface LangChain."""
    from langchain_core.embeddings import Embeddings

    class ProjectEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return project_embeddings.get_embeddings(texts, kind="passage")

        def embed_query(self, text: str) -> list[float]:
            return project_embeddings.get_embeddings([text], kind="query")[0]

    return ProjectEmbeddings()


def _create_judge_client() -> Any:
    """Crée explicitement le juge Gemini avec la signature publique stable du projet."""
    judge_model = str(
        getattr(config, "GEMINI_JUDGE_MODEL", getattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite"))
    )
    return create_llm_client(temperature=0, model_name=judge_model)


class _RagasErrorCapture(logging.Handler):
    """Capture les avertissements d’échec internes que RAGAS convertit en NaN."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.errors: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if any(token in message.casefold() for token in ("exception", "error", "failed", "job[", "échec")):
            if record.exc_info and record.exc_info[1]:
                message = f"{message}: {record.exc_info[1]}"
            self.errors.append(message[:1000])


def _first_ragas_error(result: Any, scores: pd.DataFrame, observed_errors: list[str] | None = None) -> str | None:
    """Recherche la première exception conservée/loguée par RAGAS pour expliquer ses NaN."""
    if observed_errors:
        return observed_errors[0]
    for column in scores.columns:
        if "error" in str(column).lower() or "exception" in str(column).lower():
            for value in scores[column].tolist():
                if value is not None and not (isinstance(value, float) and pd.isna(value)) and str(value).strip():
                    return str(value)[:1000]
    for attr in ("errors", "_errors", "exceptions"):
        errors = getattr(result, attr, None)
        if errors:
            try:
                for row in errors:
                    if row:
                        for value in row.values() if isinstance(row, dict) else row:
                            if value:
                                return str(value)[:1000]
            except (TypeError, AttributeError):
                return str(errors)[:1000]
    return None


def _validate_evaluation_records(records: list[dict[str, Any]]) -> None:
    """Refuse les lignes inexploitables avant leur passage à RAGAS."""
    for index, record in enumerate(records, start=1):
        missing = [name for name in ("question", "answer", "contexts") if name not in record]
        if missing:
            raise ValueError(f"Réponse valide {index}: champs RAGAS absents: {', '.join(missing)}.")
        if not str(record.get("question") or "").strip() or not str(record.get("answer") or "").strip():
            raise ValueError(f"Réponse valide {index}: question ou réponse vide.")
        if not isinstance(record.get("contexts"), (list, tuple)) or not record["contexts"]:
            raise ValueError(f"Réponse valide {index}: aucun contexte récupéré.")


def evaluate(records: list[dict[str, Any]], judge: Any | None = None) -> pd.DataFrame:
    """Évalue les générations réussies; ContextRecall n'utilise que les références renseignées."""
    valid = [record for record in records if record.get("status") == "ok"]
    if not valid:
        return pd.DataFrame(columns=list(METRICS))
    _validate_evaluation_records(valid)
    from ragas import EvaluationDataset, evaluate as ragas_evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    try:
        from ragas.metrics import LLMContextPrecisionWithoutReference
    except ImportError:
        LLMContextPrecisionWithoutReference = None

    try:
        from ragas.run_config import RunConfig
    except ImportError:
        from ragas import RunConfig

    judge_model = str(getattr(config, "GEMINI_JUDGE_MODEL", getattr(config, "GEMINI_MODEL", "gemini-2.5-flash-lite")))
    active_judge = judge if judge is not None else _create_judge_client()
    llm_wrapper = LangchainLLMWrapper(active_judge)
    embedding_wrapper = LangchainEmbeddingsWrapper(_ragas_embeddings())
    run_config = RunConfig(
        timeout=int(getattr(config, "RAGAS_TIMEOUT", 600)),
        # Les reprises sont maîtrisées dans l'adaptateur Gemini pour respecter le quota.
        max_retries=0,
        max_workers=1,
    )

    def make_dataset(items: list[dict[str, Any]]) -> Any:
        return EvaluationDataset.from_list(
            [
                {
                    "user_input": record["question"],
                    "response": record["answer"],
                    "retrieved_contexts": list(record["contexts"]),
                    "reference": str(record.get("reference") or ""),
                }
                for record in items
            ]
        )

    scored = pd.DataFrame(index=range(len(valid)), columns=list(METRICS), dtype="float64")
    referenced_positions = [i for i, record in enumerate(valid) if str(record.get("reference") or "").strip()]
    if len(referenced_positions) == len(valid):
        precision_metric = ContextPrecision()
        precision_type = "reference"
    elif LLMContextPrecisionWithoutReference is not None:
        precision_metric = LLMContextPrecisionWithoutReference()
        precision_type = "sans référence"
    else:
        # Compatibilité avec les versions RAGAS où seule la métrique héritée existe.
        precision_metric = ContextPrecision()
        precision_type = "héritée (référence requise)"
        _LOG.warning("Cette version RAGAS ne propose pas LLMContextPrecisionWithoutReference.")
    _LOG.info("Métrique context_precision choisie : %s.", precision_type)
    capture = _RagasErrorCapture()
    ragas_logger = logging.getLogger("ragas")
    ragas_logger.addHandler(capture)
    try:
        with span("rag.ragas_evaluate", question_count=len(valid), judge_model=judge_model):
            base_result = ragas_evaluate(
                dataset=make_dataset(valid),
                metrics=[Faithfulness(), AnswerRelevancy(), precision_metric],
                llm=llm_wrapper,
                embeddings=embedding_wrapper,
                run_config=run_config,
            )
        base_scores = base_result.to_pandas().reset_index(drop=True)
        if len(base_scores) != len(valid):
            raise ValueError(f"RAGAS a retourné {len(base_scores)} lignes de base pour {len(valid)} réponses.")
        score_column = {
            "faithfulness": ("faithfulness",),
            "answer_relevancy": ("answer_relevancy",),
            "context_precision": (
                "context_precision",
                "llm_context_precision_without_reference",
            ),
        }
        for metric, candidates in score_column.items():
            actual_column = next((name for name in candidates if name in base_scores), None)
            if actual_column is None:
                raise ValueError(
                    f"RAGAS n'a pas retourné la métrique attendue '{metric}' "
                    f"(colonnes possibles : {', '.join(candidates)})."
                )
            values = pd.to_numeric(base_scores[actual_column], errors="coerce")
            if values.notna().sum() == 0:
                first_error = _first_ragas_error(base_result, base_scores, capture.errors)
                detail = f" Première erreur RAGAS : {first_error}" if first_error else " RAGAS n'a exposé aucun détail d'exception dans son résultat."
                raise RuntimeError(f"RAGAS n'a produit aucun score valide pour '{metric}'.{detail}")
            if values.isna().any():
                _LOG.warning("RAGAS a produit %d score(s) NaN pour '%s'.", int(values.isna().sum()), metric)
            scored[metric] = values.to_numpy()

        if referenced_positions:
            with span("rag.ragas_context_recall", question_count=len(referenced_positions)):
                recall_result = ragas_evaluate(
                    dataset=make_dataset([valid[i] for i in referenced_positions]),
                    metrics=[ContextRecall()],
                    llm=llm_wrapper,
                    embeddings=embedding_wrapper,
                    run_config=run_config,
                )
                recall_scores = recall_result.to_pandas().reset_index(drop=True)
            if len(recall_scores) != len(referenced_positions):
                raise ValueError(
                    f"RAGAS a retourné {len(recall_scores)} lignes de rappel pour "
                    f"{len(referenced_positions)} références renseignées."
                )
            if "context_recall" not in recall_scores:
                raise ValueError("RAGAS n'a pas retourné la métrique attendue 'context_recall'.")
            recall_values = pd.to_numeric(recall_scores["context_recall"], errors="coerce")
            if recall_values.notna().sum() == 0:
                first_error = _first_ragas_error(recall_result, recall_scores, capture.errors)
                detail = f" Première erreur RAGAS : {first_error}" if first_error else " RAGAS n'a exposé aucun détail d'exception dans son résultat."
                raise RuntimeError(f"RAGAS n'a produit aucun score valide pour 'context_recall'.{detail}")
            if recall_values.isna().any():
                _LOG.warning("RAGAS a produit %d score(s) NaN pour 'context_recall'.", int(recall_values.isna().sum()))
            scored.loc[referenced_positions, "context_recall"] = recall_values.to_numpy()
        missing_references = len(valid) - len(referenced_positions)
        if missing_references:
            _LOG.warning(
                "context_recall non calculé pour %d réponse(s) sans référence; cellules NaN intentionnelles.",
                missing_references,
            )
    finally:
        ragas_logger.removeHandler(capture)
    scored = scored.reset_index(drop=True)
    score_rows = []
    for index, record in enumerate(valid):
        metrics = {
            metric: (float(scored.at[index, metric]) if pd.notna(scored.at[index, metric]) else None)
            for metric in METRICS
        }
        score_rows.append(metrics)
        log_event(
            "ragas.scores",
            question=record.get("question", ""),
            category=record.get("category", "non_classé"),
            metrics=metrics,
        )
    aggregate = {}
    for metric in METRICS:
        values = [row[metric] for row in score_rows if row[metric] is not None]
        aggregate[metric] = sum(values) / len(values) if values else None
    log_event("ragas.scores_aggregate", question_count=len(valid), metrics=aggregate)
    return scored


def _write_results(records: list[dict[str, Any]], evaluation: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Assemble les métriques sans perdre les échecs ou les doublons de question."""
    success_positions = [i for i, record in enumerate(records) if record.get("status") == "ok"]
    if len(evaluation) != len(success_positions):
        raise ValueError(
            f"RAGAS a retourné {len(evaluation)} lignes pour {len(success_positions)} réponses valides."
        )
    scores = pd.DataFrame(index=range(len(records)), columns=METRICS, dtype="float64")
    for metric in METRICS:
        if metric in evaluation:
            scores.loc[success_positions, metric] = pd.to_numeric(evaluation[metric], errors="coerce").to_numpy()
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        row = {
            "status": record.get("status", "error"),
            "error": record.get("error", ""),
            "category": record.get("category", "non_classé"),
            "question": record.get("question", ""),
            "answer": record.get("answer", ""),
            "contexts": json.dumps(record.get("contexts", []), ensure_ascii=False),
            "reference": record.get("reference", ""),
            "route_used": record.get("route_used", "rag"),
            "sql_generated": record.get("sql_generated", ""),
            "sql_error": record.get("sql_error", ""),
        }
        row.update({metric: scores.at[index, metric] for metric in METRICS})
        rows.append(row)
    frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    frame["status"] = frame["status"].astype(str)
    frame["error"] = frame["error"].fillna("").astype(str)
    out_path = Path(config.SCORES_CSV)
    category_path = Path(config.CATEGORY_SCORES_CSV)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    category_path.parent.mkdir(parents=True, exist_ok=True)
    # Une exécution limitée ne détruit ni les scores valides ni les questions hors filtre.
    if out_path.is_file():
        try:
            previous = pd.read_csv(out_path)
            previous = previous.rename(columns={
                name: target for name, target in {"user_input": "question", "response": "answer"}.items()
                if name in previous.columns and target not in previous.columns
            })
            if "status" not in previous:
                previous["status"] = "ok"
            if "error" not in previous:
                previous["error"] = ""
            for column in OUTPUT_COLUMNS:
                if column not in previous:
                    previous[column] = "non_classé" if column == "category" else ""
            previous = previous[OUTPUT_COLUMNS]
            keys = ["question", "category", "reference"]
            for data in (previous, frame):
                for name in keys:
                    data[name] = data[name].fillna("").astype(str)
            old_by_key: dict[tuple[str, ...], pd.Series] = {}
            for _, old_row in previous.iterrows():
                old_by_key[tuple(old_row[name] for name in keys)] = old_row
            current_keys: set[tuple[str, ...]] = set()
            for idx, row in frame.iterrows():
                key = tuple(row[name] for name in keys)
                current_keys.add(key)
                old_row = old_by_key.get(key)
                if old_row is None or row.get("status") != "ok":
                    continue
                for metric in METRICS:
                    if pd.isna(row[metric]):
                        old_value = pd.to_numeric(pd.Series([old_row.get(metric)]), errors="coerce").iloc[0]
                        if pd.notna(old_value):
                            frame.at[idx, metric] = old_value
            # Préserver les lignes qui ne font pas partie de cette sélection/categories.
            untouched = [row for key, row in old_by_key.items() if key not in current_keys]
            if untouched:
                frame = pd.concat([frame, pd.DataFrame(untouched).reindex(columns=OUTPUT_COLUMNS)], ignore_index=True)
            # Ni une ligne échouée courante ni une ancienne ligne échouée conservée
            # ne doit porter de scores hérités d'une exécution antérieure.
            frame.loc[frame["status"] != "ok", list(METRICS)] = float("nan")
        except Exception as exc:
            _LOG.warning("Scores antérieurs illisibles (%s); la fusion est ignorée.", type(exc).__name__)
    frame.to_csv(out_path, index=False)
    category = frame.groupby("category", dropna=False)[list(METRICS)].mean(numeric_only=True).reset_index()
    category.insert(1, "questions", frame.groupby("category", dropna=False).size().values)
    category.to_csv(category_path, index=False)
    nan_count = int(frame[list(METRICS)].isna().sum().sum())
    return frame, nan_count


def _parse_categories(values: Iterable[str] | None) -> set[str] | None:
    if not values:
        return None
    categories = {part.strip().casefold() for value in values for part in value.split(",") if part.strip()}
    return categories or None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=config.QUESTIONS_FILE)
    parser.add_argument("--mode", choices=("rag", "sql", "hybrid"), default="hybrid",
                        help="Mode rag, sql ou routage hybride SQL+RAG (défaut: hybrid).")
    parser.add_argument("--db", type=Path, default=Path("data/processed/nba.db"),
                        help="Fichier SQLite NBA utilisé en mode hybrid (défaut: data/processed/nba.db).")
    parser.add_argument("--compare", type=Path, help="JSON baseline (export de scores ou résumé) à comparer.")
    parser.add_argument("--limit", type=int, default=int(getattr(config, "RAGAS_MAX_QUESTIONS", 0)))
    parser.add_argument(
        "--categories", nargs="+", help="Catégories à inclure (séparées par espaces ou virgules)."
    )
    parser.add_argument("--reuse-cache", action="store_true", help="Réutiliser le cache de réponses existant.")
    parser.add_argument("--resume", action="store_true", help="Reprendre les générations déjà mises en cache.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.limit < 0:
        parser.error("--limit doit être positif ou nul")
    rows = load_qa_dataset(args.questions)
    selected_categories = _parse_categories(args.categories)
    if selected_categories:
        rows = [row for row in rows if row["category"].casefold() in selected_categories]
        found = {row["category"].casefold() for row in rows}
        missing = selected_categories - found
        if missing:
            _LOG.warning("Catégories absentes du jeu : %s", ", ".join(sorted(missing)))
    if args.limit:
        rows = rows[: args.limit]
    rpm = max(1, int(os.getenv("RAG_JUDGE_RPM", "8")))
    _LOG.info(
        "Échantillons sélectionnés : %d. Appels planifiés (ordre de grandeur) : "
        "%d génération(s) + jusqu’à %d appels juge RAGAS, hors embeddings et cache. "
        "Débit Gemini global génération/juge : %d/minute.",
        len(rows), len(rows), 4 * len(rows), rpm,
    )
    if args.mode in {"hybrid", "sql"}:
        records = build_ragas_dataset(rows, reuse_cache=args.reuse_cache or args.resume,
                                      mode=args.mode, database=args.db)
    else:
        # Appel conservé à la signature historique pour les intégrations/tests patchant le builder.
        records = build_ragas_dataset(rows, reuse_cache=args.reuse_cache or args.resume)
    generation_successes = sum(record.get("status") == "ok" for record in records)
    generation_errors = len(records) - generation_successes
    if not generation_successes:
        raise RuntimeError(
            "Aucune génération utilisable. Les erreurs de génération sont détaillées ci-dessus; "
            "aucun fichier de scores n'a été modifié."
        )
    try:
        # Pré-contrôle distinct; l'échec conserve l'exception réelle et n'écrase aucun score.
        judge = _create_judge_client()
    except Exception as exc:
        message = _safe_error(exc)
        _LOG.error("Pré-contrôle du juge RAGAS impossible : %s", message)
        raise RuntimeError(f"Impossible de créer le juge RAGAS ({message}). Aucun score écrit.") from exc
    try:
        evaluation = evaluate(records, judge=judge)
    except Exception as exc:
        message = _safe_error(exc)
        _LOG.error("Évaluation RAGAS interrompue; les réponses générées restent en cache : %s", message)
        raise
    frame, nan_count = _write_results(records, evaluation)
    try:
        scores_json_path = Path(config.SCORES_JSON)
        scores_json_path.write_text(
            json.dumps(frame.to_dict(orient="records"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if args.compare:
            comparison_json, comparison_md = _write_comparison(scores_json_path, frame, args.compare)
            _LOG.info("Comparaison avant/après : %s; %s.", comparison_json, comparison_md)
    except (OSError, TypeError) as exc:
        _LOG.warning("Export JSON des scores impossible (%s).", type(exc).__name__)
    _LOG.info(
        "Lignes conservées : %d; générations réussies : %d; erreurs de génération : %d; "
        "erreurs d'évaluation : 0.",
        len(frame), generation_successes, generation_errors,
    )
    _LOG.info("Valeurs NaN dans les quatre métriques : %d.", nan_count)
    _LOG.info("Fichiers produits : %s; %s.", config.SCORES_CSV, config.CATEGORY_SCORES_CSV)
    print(frame[["status", "category", "question", *METRICS]].to_string(index=False))
    print(f"\nRésumé : {len(frame)} questions, {nan_count} valeurs NaN sur les métriques.")


if __name__ == "__main__":
    main()
