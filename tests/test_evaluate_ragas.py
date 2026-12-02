"""Offline unit coverage for the current RAGAS evaluation adapters."""
import json

import pandas as pd
import pytest
from src import config

from src.evaluation import evaluate_ragas as e


@pytest.fixture(autouse=True)
def disable_shared_rate_limit_sleep(monkeypatch):
    """Never wait on production RPM pacing in these offline unit tests."""
    class NoWaitLimiter:
        def acquire(self):
            return None

    monkeypatch.setattr(e, "get_shared_rate_limiter", NoWaitLimiter)


def test_load_qa_dataset_and_validation(tmp_path, caplog):
    source = tmp_path / "questions.csv"
    pd.DataFrame(
        {
            "question": [" q ", "", None],
            "reference": ["truth", "x", "z"],
            "catégorie": ["A", None, "B"],
        }
    ).to_csv(source, index=False)
    records = e.load_qa_dataset(source)
    # The current API returns one normalized record per CSV row, not a
    # (questions, references) tuple.
    assert isinstance(records, list) and len(records) == 3
    assert records == [
        {"question": "q", "reference": "truth", "category": "A"},
        {"question": "", "reference": "x", "category": "non_classé"},
        {"question": "", "reference": "z", "category": "B"},
    ]
    assert "question vide" in caplog.text
    with pytest.raises(FileNotFoundError):
        e.load_qa_dataset(tmp_path / "missing.csv")
    pd.DataFrame({"q": ["x"]}).to_csv(source, index=False)
    with pytest.raises(ValueError, match="question"):
        e.load_qa_dataset(source)


def test_cache_reader_tolerates_bad_jsonl(tmp_path, caplog):
    path = tmp_path / "cache.jsonl"
    path.write_text(
        '{bad}\n'
        + json.dumps({"key": "k", "status": "ok", "answer": "x", "contexts": []})
        + "\n{}\n"
        + json.dumps({"key": "failed", "status": "error"})
        + "\n",
        encoding="utf-8",
    )
    assert e._read_cache(path) == {
        "k": {"key": "k", "status": "ok", "answer": "x", "contexts": []}
    }
    assert "ignorée" in caplog.text
    assert e._read_cache(tmp_path / "absent.jsonl") == {}


def test_build_ragas_dataset_cache_and_mocked_services(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_EVAL_PYDANTIC_AI", "0")
    monkeypatch.setattr(e.config, "SEARCH_K", 2)
    monkeypatch.setattr(e.project_embeddings, "get_embedding_model_name", lambda: "local:e5")

    class Store:
        def __init__(self):
            self.loaded = False

        def load(self):
            self.loaded = True

        def search(self, question, top_k):
            assert question == "q" and top_k == 2
            return [{"text": "context"}]

    class LLM:
        def generate_content(self, prompt, **kwargs):
            assert "Question : q" in prompt
            return "answer"

    store, llm = Store(), LLM()
    cache = tmp_path / "cache.jsonl"
    records = e.build_ragas_dataset(
        [{"question": "q", "reference": "truth", "category": "NBA"}],
        store=store,
        llm=llm,
        cache_path=cache,
    )
    assert store.loaded
    assert records[0]["status"] == "ok"
    assert records[0]["answer"] == "answer"
    assert records[0]["reference"] == "truth"
    assert records[0]["contexts"] == ["context"]

    # Cache hits reuse the stored answer/contexts and do not call services.
    class Unused:
        def load(self):
            # The implementation loads the configured index once before iterating.
            pass

        def search(self, *args, **kwargs):
            raise AssertionError("cache hit should not search")

    reused = e.build_ragas_dataset(
        [{"question": "q", "reference": "truth", "category": "NBA"}],
        reuse_cache=True,
        store=Unused(),
        llm=llm,
        cache_path=cache,
    )
    assert reused[0]["answer"] == "answer"
    assert reused[0]["contexts"] == ["context"]


def test_ragas_embedding_adapter(monkeypatch):
    monkeypatch.setattr(
        e.project_embeddings,
        "get_embeddings",
        lambda texts, kind: [[1, 2] for _ in texts],
    )
    emb = e._ragas_embeddings()
    assert emb.embed_documents(["x"]) == [[1, 2]]
    assert emb.embed_query("x") == [1, 2]


def test_evaluate_adapter(monkeypatch):
    import sys
    import types

    class Wrapper:
        def __init__(self, obj):
            self.obj = obj

    class Dataset:
        @classmethod
        def from_list(cls, records):
            return records

    class Metric:
        pass

    class RunConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Result:
        def __init__(self, frame):
            self.frame = frame

        def to_pandas(self):
            return self.frame

    calls = []

    def fake_evaluate(**kwargs):
        calls.append(kwargs)
        names = [type(metric).__name__ for metric in kwargs["metrics"]]
        if any(name == "ContextRecall" for name in names):
            return Result(pd.DataFrame({"context_recall": [0.9]}))
        return Result(
            pd.DataFrame(
                {
                    "faithfulness": [0.8],
                    "answer_relevancy": [0.7],
                    "context_precision": [0.6],
                }
            )
        )

    ragas = types.ModuleType("ragas")
    ragas.EvaluationDataset = Dataset
    ragas.evaluate = fake_evaluate
    ragas.RunConfig = RunConfig
    embeddings = types.ModuleType("ragas.embeddings")
    embeddings.LangchainEmbeddingsWrapper = Wrapper
    llms = types.ModuleType("ragas.llms")
    llms.LangchainLLMWrapper = Wrapper
    metrics = types.ModuleType("ragas.metrics")
    for name in (
        "AnswerRelevancy",
        "ContextPrecision",
        "ContextRecall",
        "Faithfulness",
        "LLMContextPrecisionWithoutReference",
    ):
        setattr(metrics, name, type(name, (Metric,), {}))
    run_config = types.ModuleType("ragas.run_config")
    run_config.RunConfig = RunConfig
    monkeypatch.setitem(sys.modules, "ragas", ragas)
    monkeypatch.setitem(sys.modules, "ragas.embeddings", embeddings)
    monkeypatch.setitem(sys.modules, "ragas.llms", llms)
    monkeypatch.setitem(sys.modules, "ragas.metrics", metrics)
    monkeypatch.setitem(sys.modules, "ragas.run_config", run_config)
    monkeypatch.setattr(e, "_ragas_embeddings", lambda: "project embeddings")

    result = e.evaluate(
        [
            {
                "status": "ok",
                "question": "q",
                "answer": "a",
                "contexts": ["context"],
                "reference": "truth",
            }
        ],
        judge="offline judge",
    )
    assert list(result.columns) == list(e.METRICS)
    assert result.iloc[0].to_dict() == {
        "faithfulness": 0.8,
        "answer_relevancy": 0.7,
        "context_precision": 0.6,
        "context_recall": 0.9,
    }
    assert len(calls) == 2  # base metrics first, reference-only recall second
    assert calls[0]["llm"].obj == "offline judge"
    assert calls[0]["dataset"][0] == {
        "user_input": "q",
        "response": "a",
        "retrieved_contexts": ["context"],
        "reference": "truth",
    }
    assert [type(metric).__name__ for metric in calls[0]["metrics"]] == [
        "Faithfulness", "AnswerRelevancy", "ContextPrecision"
    ]
    assert [type(metric).__name__ for metric in calls[1]["metrics"]] == ["ContextRecall"]


def test_retry_policy_and_cache_roundtrip(tmp_path, monkeypatch):
    sleeps = []
    limiter = e.SlidingWindowRateLimiter(1, window_seconds=0, sleep=lambda _delay: None)
    attempts = iter([RuntimeError("429 RESOURCE_EXHAUSTED retryDelay 4s"), "ok"])
    def operation():
        value = next(attempts)
        if isinstance(value, Exception): raise value
        return value
    assert e.call_with_retry(operation, limiter, retries=1, sleep=sleeps.append) == "ok"
    assert sleeps == [4.0]
    # The implementation retries both quota errors (429) and temporary
    # service unavailability (503). Other errors are not retryable.
    assert e._retry_delay(RuntimeError("503 unavailable"), 0, 1) == 5.0
    assert e._retry_delay(RuntimeError("429 unavailable"), 0, 1) == 1.0
    assert e._retry_delay(RuntimeError("429 unavailable"), 2, 1) == 4.0
    assert e._retry_delay(RuntimeError("ordinary failure"), 0, 1) is None
    assert e._safe_error(RuntimeError("oops secret")) == "RuntimeError: oops secret"
    monkeypatch.setattr(config, "GEMINI_API_KEY", "secret")
    assert "[MASQUÉ]" in e._safe_error(RuntimeError("bad secret"))
    path = tmp_path / "nested" / "cache.jsonl"
    e._write_cache(path, {"a": {"key": "a", "status": "ok", "answer": "yes"}})
    assert e._read_cache(path)["a"]["answer"] == "yes"


def test_build_dataset_records_empty_context_and_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_EVAL_PYDANTIC_AI", "0")
    class Store:
        def load(self): pass
        def search(self, question, top_k):
            if question == "bad": raise RuntimeError("down")
            if question == "empty": return []
            return [{"page_content": " useful "}, {"text": "  "}]
    class LLM:
        def generate_content(self, prompt, **kwargs): return "" if "Contexte:\n\n" in prompt else "answer"
    rows = e.build_ragas_dataset(
        [{"question": ""}, {"question": "empty"}, {"question": "bad"}, {"question": "ok"}],
        store=Store(), llm=LLM(), limiter=type("Limiter", (), {"acquire": lambda self: None})(), cache_path=tmp_path / "cache.jsonl")
    assert [r["status"] for r in rows] == ["error", "ok", "error", "ok"]
    assert rows[1]["contexts"] == [] and rows[1]["status"] == "ok"
    assert "RuntimeError" in rows[2]["error"]
    assert rows[3]["contexts"] == [" useful "]
    assert e.evaluate([rows[0]]) .empty
    with pytest.raises(ValueError, match="aucun contexte"):
        e._validate_evaluation_records([{"question":"q", "answer":"a", "contexts":[]}])


def test_structured_answer_path_and_pydantic_agent_fallback(monkeypatch):
    class Output:
        answer = "typed"
        sources = ["exact context"]
    class Agent:
        def run_sync(self, prompt):
            assert "exact context" in prompt
            return type("Result", (), {"output": Output()})()
    result = e._generate_answer("q", ["exact context"], "model", None, Agent(), e.SlidingWindowRateLimiter(), 0, 0)
    assert result == {"answer":"typed", "sources":["exact context"]}


def test_evaluation_validation_and_report_export(tmp_path, monkeypatch):
    records = [
        {"status":"ok", "category":"A", "question":"q", "answer":"a", "contexts":["c"], "reference":"r"},
        {"status":"error", "category":"B", "question":"bad", "answer":"", "contexts":[], "reference":""},
    ]
    with pytest.raises(ValueError, match="champs RAGAS"):
        e._validate_evaluation_records([{"question":"q"}])
    monkeypatch.setattr(config, "SCORES_CSV", tmp_path / "scores.csv")
    monkeypatch.setattr(config, "CATEGORY_SCORES_CSV", tmp_path / "cats.csv")
    frame, nans = e._write_results(records, pd.DataFrame({m:[0.5] for m in e.METRICS}))
    assert len(frame) == 2 and nans == 4
    assert (tmp_path / "scores.csv").exists() and (tmp_path / "cats.csv").exists()
    assert frame.loc[0, "contexts"] == '["c"]'
    # Existing rows survive when an invocation covers a subset.
    subset, _ = e._write_results(records[:1], pd.DataFrame({m:[0.8] for m in e.METRICS}))
    assert len(subset) == 2


def test_category_parser_and_main_cli(monkeypatch, tmp_path, capsys):
    assert e._parse_categories(None) is None
    assert e._parse_categories([" A, b ", "", "C"]) == {"a", "b", "c"}
    monkeypatch.setattr(e, "load_qa_dataset", lambda path: [
        {"question":"q1", "category":"A", "reference":"r"},
        {"question":"q2", "category":"B", "reference":"r"}])
    monkeypatch.setattr(e, "build_ragas_dataset", lambda rows, reuse_cache=False: [
        {"status":"ok", "category":r["category"], "question":r["question"], "answer":"a", "contexts":["c"], "reference":"r"} for r in rows])
    monkeypatch.setattr(e, "_create_judge_client", lambda: "offline")
    monkeypatch.setattr(e, "evaluate", lambda rows, judge: pd.DataFrame({m:[0.5] for m in e.METRICS}))
    monkeypatch.setattr(e, "_write_results", lambda records, scores: (pd.DataFrame([{**r, **{m:0.5 for m in e.METRICS}} for r in records]), 0))
    monkeypatch.setattr(config, "SCORES_JSON", tmp_path / "scores.json")
    e.main(["--categories", "A", "--limit", "1", "--resume"])
    assert "q1" in capsys.readouterr().out
    with pytest.raises(SystemExit): e.main(["--limit", "-1"])
