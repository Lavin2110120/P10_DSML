"""RAGAS evaluation using the project vector store and configured Gemini models."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.llm import embeddings as project_embeddings
from src.llm.gemini_client import GeminiClient, create_llm_client
from src.observability import span
from src.rag.vector_store import VectorStoreManager
from src.ssl_bypass import apply_ssl_bypass

apply_ssl_bypass()
_LOG = logging.getLogger(__name__)


def load_qa_dataset(path: Path | str | None = None) -> tuple[list[dict[str, Any]], bool]:
    """Load questions, optional references, and optional category labels."""
    source = Path(path) if path is not None else Path(config.QUESTIONS_FILE)
    if not source.is_file():
        raise FileNotFoundError(f"Fichier de questions introuvable : {source}")
    frame = pd.read_csv(source)
    if "question" not in frame.columns:
        raise ValueError(f"Colonne 'question' manquante dans {source}")
    ground_truth_column = next(
        (column for column in ("ground_truth_expected", "ground_truth", "reference") if column in frame.columns),
        None,
    )
    category_column = next((column for column in ("category", "catégorie") if column in frame.columns), None)
    qa: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        question = "" if pd.isna(row["question"]) else str(row["question"]).strip()
        if not question:
            _LOG.warning("Question vide ignorée dans %s.", source)
            continue
        item: dict[str, Any] = {"question": question, "ground_truth": ""}
        if ground_truth_column and pd.notna(row[ground_truth_column]):
            item["ground_truth"] = str(row[ground_truth_column])
        if category_column:
            item["category"] = str(row[category_column]) if pd.notna(row[category_column]) else "non_classé"
        qa.append(item)
    return qa, category_column is not None


def _cache_read(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    cache[item["key"]] = item
                except (ValueError, KeyError, TypeError):
                    _LOG.warning("Ligne JSONL de cache ignorée.")
    return cache


def build_ragas_dataset(qa: list[dict[str, Any]], reuse_cache: bool = False) -> list[dict[str, Any]]:
    """Retrieve contexts, generate answers, and update a reusable JSONL cache."""
    cache_file = Path(config.ANSWERS_CACHE_FILE)
    cache = _cache_read(cache_file) if reuse_cache else {}
    store = VectorStoreManager()
    store.load()
    llm = GeminiClient()
    records: list[dict[str, Any]] = []
    for item in qa:
        question = item["question"]
        cache_material = "\0".join((
            getattr(config, "GEMINI_MODEL", ""),
            getattr(config, "EMBEDDING_PROVIDER", ""),
            project_embeddings.get_embedding_model_name(),
            question,
        ))
        key = hashlib.sha256(cache_material.encode("utf-8")).hexdigest()
        if key in cache:
            record = dict(cache[key])
        else:
            try:
                with span("rag.evaluate_retrieve_answer", question_length=len(question)):
                    retrieved = store.search(question, top_k=config.SEARCH_K)
                    contexts = [str(doc.get("text") or doc.get("content") or doc.get("page_content") or "") for doc in retrieved]
                    prompt = f"Question : {question}\n\nContexte :\n" + "\n\n---\n\n".join(contexts)
                    response = llm.generate_content(prompt)
                record = {
                    "key": key,
                    "user_input": question,
                    "response": response,
                    "retrieved_contexts": contexts,
                    "reference": item.get("ground_truth", ""),
                }
            except Exception as exc:
                _LOG.warning("Question ignorée (%s) : %s", question[:60], exc)
                continue
        record["user_input"] = question
        record.setdefault("retrieved_contexts", [])
        if item.get("ground_truth"):
            record["reference"] = item["ground_truth"]
        if "category" in item:
            record["category"] = item["category"]
        records.append(record)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    merged = dict(cache)
    for record in records:
        merged[record["key"]] = {key: value for key, value in record.items() if key != "category"}
    cache_file.write_text(
        "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in merged.values()),
        encoding="utf-8",
    )
    return records


def _ragas_embeddings():
    """Expose the configured provider through RAGAS's LangChain interface."""
    from langchain_core.embeddings import Embeddings

    class ProjectEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return project_embeddings.get_embeddings(texts, kind="passage")

        def embed_query(self, text: str) -> list[float]:
            return project_embeddings.get_embeddings([text], kind="query")[0]

    return ProjectEmbeddings()


def evaluate(records: list[dict[str, Any]]):
    """Run RAGAS metrics with project Gemini judge and configured embeddings."""
    from ragas import EvaluationDataset, evaluate as ragas_evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    try:
        from ragas.run_config import RunConfig
    except ImportError:
        from ragas import RunConfig

    judge = create_llm_client(temperature=0, model_name=getattr(config, "GEMINI_JUDGE_MODEL", config.GEMINI_MODEL))
    dataset = EvaluationDataset.from_list([
        {key: record.get(key) for key in ("user_input", "response", "retrieved_contexts", "reference")}
        for record in records
    ])
    return ragas_evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
        llm=LangchainLLMWrapper(judge),
        embeddings=LangchainEmbeddingsWrapper(_ragas_embeddings()),
        run_config=RunConfig(
            timeout=int(config.RAGAS_TIMEOUT),
            max_retries=int(config.RAGAS_MAX_RETRIES),
            max_workers=int(config.RAGAS_MAX_WORKERS),
        ),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-cache", action="store_true", help="Réutiliser les réponses de answers_cache.jsonl")
    parser.add_argument("--questions", type=Path, default=config.QUESTIONS_FILE)
    parser.add_argument(
        "--limit", type=int, default=int(getattr(config, "RAGAS_MAX_QUESTIONS", 0)),
        help="Limiter les questions (0 = toutes; valeur par défaut configurable via RAGAS_MAX_QUESTIONS).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    questions, has_category = load_qa_dataset(args.questions)
    if args.limit < 0:
        parser.error("--limit doit être positif ou nul")
    if args.limit:
        questions = questions[:args.limit]
        _LOG.info("Limite d'évaluation appliquée : %d questions.", len(questions))
    records = build_ragas_dataset(questions, args.reuse_cache)
    if not records:
        raise RuntimeError("Aucun échantillon évaluable; vérifiez l'index, la clé Gemini et le jeu de questions.")
    Path(config.REPORTS_DIR).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(config.RAGAS_INPUT_FILE, index=False)
    result = evaluate(records)
    scores = result.to_pandas()
    if has_category:
        category_by_question = {record["user_input"]: record.get("category", "non_classé") for record in records}
        scores["category"] = scores["user_input"].map(category_by_question).fillna("non_classé")
        numeric_columns = scores.select_dtypes(include="number").columns.tolist()
        scores.groupby("category")[numeric_columns].mean().reset_index().to_csv(
            config.CATEGORY_SCORES_CSV, index=False
        )
    Path(config.EVALUATION_DIR).mkdir(parents=True, exist_ok=True)
    scores.to_csv(config.SCORES_CSV, index=False)
    Path(config.SCORES_JSON).write_text(
        json.dumps(result.scores, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _LOG.info("Évaluation enregistrée : %s et %s", config.SCORES_CSV, config.SCORES_JSON)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
