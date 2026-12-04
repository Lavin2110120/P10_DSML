"""Tests hors-ligne de l'évaluateur RAGAS (source src/evaluation)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src import config
from src.evaluation import evaluate_ragas as e


class NoWait:
    def acquire(self):
        pass


def _good_record(**updates):
    row = {"status": "ok", "question": "q", "answer": "a", "contexts": ["ctx"], "reference": "truth"}
    row.update(updates)
    return row


def _install_ragas(monkeypatch, evaluator):
    import sys
    import types

    class Wrapper:
        def __init__(self, obj): self.obj = obj

    class Dataset:
        @classmethod
        def from_list(cls, rows): return rows

    class RunConfig:
        def __init__(self, **kwargs): self.kwargs = kwargs

    class Metric:
        def __init__(self): pass

    ragas = types.ModuleType("ragas"); ragas.__path__ = []
    ragas.EvaluationDataset = Dataset; ragas.evaluate = evaluator; ragas.RunConfig = RunConfig
    embeddings = types.ModuleType("ragas.embeddings"); embeddings.LangchainEmbeddingsWrapper = Wrapper
    llms = types.ModuleType("ragas.llms"); llms.LangchainLLMWrapper = Wrapper
    metrics = types.ModuleType("ragas.metrics")
    for name in ("AnswerRelevancy", "ContextPrecision", "ContextRecall", "Faithfulness", "LLMContextPrecisionWithoutReference"):
        setattr(metrics, name, type(name, (Metric,), {}))
    run_config = types.ModuleType("ragas.run_config"); run_config.RunConfig = RunConfig
    for name, module in (("ragas", ragas), ("ragas.embeddings", embeddings), ("ragas.llms", llms),
                         ("ragas.metrics", metrics), ("ragas.run_config", run_config)):
        monkeypatch.setitem(sys.modules, name, module)
    return ragas, metrics


def test_load_dataset_reference_category_and_validation(tmp_path, caplog):
    path = tmp_path / "qa.csv"
    pd.DataFrame({"question": [" q ", "", None], "ground_truth_expected": [" ref ", "x", None],
                  "catégorie": ["NBA", None, "WNBA"]}).to_csv(path, index=False)
    rows = e.load_qa_dataset(path)
    assert rows == [
        {"question": "q", "reference": "ref", "category": "NBA"},
        {"question": "", "reference": "x", "category": "non_classé"},
        {"question": "", "reference": "", "category": "WNBA"},
    ]
    assert "question vide" in caplog.text
    with pytest.raises(FileNotFoundError): e.load_qa_dataset(tmp_path / "absent.csv")
    pd.DataFrame({"question": ["q"], "reference": ["r"], "category": ["A"]}).to_csv(path, index=False)
    assert e.load_qa_dataset(path)[0]["category"] == "A"
    pd.DataFrame({"q": ["q"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="question"): e.load_qa_dataset(path)


def test_cache_jsonl_reader_writer_oserror_and_key(tmp_path, monkeypatch, caplog):
    cache = tmp_path / "nested" / "cache.jsonl"
    cache.parent.mkdir()
    cache.write_text('{bad}\n' + json.dumps({"key": "good", "status": "ok", "answer": "A"}) + "\n" +
                     json.dumps({"key": "bad", "status": "error"}) + "\n{}\n[]\n", encoding="utf-8")
    assert e._read_cache(cache) == {"good": {"key": "good", "status": "ok", "answer": "A"}}
    assert "ignorée" in caplog.text
    e._write_cache(cache, {"good": {"key": "good", "status": "ok", "answer": "à"}})
    assert json.loads(cache.read_text(encoding="utf-8")) == {"key": "good", "status": "ok", "answer": "à"}
    monkeypatch.setattr(e, "_cache_key", lambda *args, **kwargs: "k")
    # Le test de clé réel est distinct du cache-key forcé pour les tests de reprise.
    monkeypatch.undo()
    monkeypatch.setattr(e.project_embeddings, "get_embedding_model_name", lambda: "local:e5")
    assert e._cache_key("q", "NBA", "r") == e._cache_key("q", "NBA", "r")
    assert e._cache_key("q", "NBA", "r") != e._cache_key("q2", "NBA", "r")
    unreadable = tmp_path / "directory-cache"
    unreadable.mkdir()
    assert e._read_cache(unreadable) == {}


def test_retry_limiter_secrets_and_retry_statuses(monkeypatch):
    now, waits = [0.0], []
    def clock(): return now[0]
    def sleep(delay): waits.append(delay); now[0] += delay
    limiter = e.SlidingWindowRateLimiter(1, 2, clock, sleep)
    limiter.acquire(); limiter.acquire()
    assert waits == [pytest.approx(2.001)]
    with pytest.raises(ValueError): e.SlidingWindowRateLimiter(0)
    assert e._retry_delay(RuntimeError("429 retry_delay 3s"), 0, 1) == 3
    assert e._retry_delay(RuntimeError("RESOURCE_EXHAUSTED"), 2, 1) == 4
    assert e._retry_delay(RuntimeError("503 unavailable"), 0, 1) == 5
    assert e._retry_delay(RuntimeError("503"), 10, 1) == 30
    assert e._retry_delay(RuntimeError("ordinary"), 0, 1) is None
    monkeypatch.setattr(config, "GEMINI_API_KEY", "secret-key")
    masked = e._safe_error(RuntimeError("secret-key " + "AIza" + "0" * 30))
    assert "secret-key" not in masked and "[MASQUÉ]" in masked and "[CLÉ GOOGLE MASQUÉE]" in masked
    assert len(e._safe_error(RuntimeError("x" * 1100))) < 1030


def test_call_with_retry_success_permanent_and_exhausted():
    attempts, waits = [0], []
    def work():
        attempts[0] += 1
        if attempts[0] < 3: raise RuntimeError("503 unavailable")
        return "ok"
    assert e.call_with_retry(work, NoWait(), retries=2, sleep=waits.append) == "ok"
    assert waits == [5, 10]
    with pytest.raises(ValueError): e.call_with_retry(lambda: (_ for _ in ()).throw(ValueError("bad")), NoWait())
    attempts[0] = 0
    def exhausted(): attempts[0] += 1; raise RuntimeError("429 quota")
    with pytest.raises(RuntimeError, match="429"): e.call_with_retry(exhausted, NoWait(), retries=1, sleep=lambda _: None)


def test_generate_agent_and_legacy_paths():
    class Agent:
        def run_sync(self, prompt):
            assert "Question : q" in prompt and "ctx" in prompt
            return SimpleNamespace(output=SimpleNamespace(answer=" typed ", sources=["source"]))
    assert e._generate_answer("q", ["ctx"], "m", None, Agent(), NoWait(), 0, 1) == {"answer": "typed", "sources": ["source"]}
    class LLM:
        def generate_content(self, prompt, **kwargs):
            assert "N'invente aucun fait" in kwargs["system_prompt"] and kwargs["temperature"] == 0.0
            return " legacy "
    assert e._generate_answer("q", ["ctx"], "m", LLM(), None, NoWait(), 0, 1) == {"answer": "legacy", "sources": ["ctx"]}
    assert e._generate_answer("q", [], "m", LLM(), None, NoWait(), 0, 1)["sources"] == []


def test_build_dataset_cache_blank_agent_fallback_and_failures(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("RAG_EVAL_PYDANTIC_AI", "false")
    monkeypatch.setenv("RAG_EVAL_MAX_RETRIES", "0")
    monkeypatch.setenv("RAG_EVAL_RETRY_BASE_DELAY_S", "0")
    monkeypatch.setattr(config, "SEARCH_K", 2)
    monkeypatch.setattr(e.project_embeddings, "get_embedding_model_name", lambda: "local:e5")
    class Store:
        def load(self): self.loaded = True
        def search(self, question, **kwargs):
            if question == "broken": raise RuntimeError("search failed")
            return [{"content": " ctx "}, {"page_content": "second"}, {"text": " "}]
    class LLM:
        def generate_content(self, *args, **kwargs): return "answer"
    path = tmp_path / "cache.jsonl"
    records = e.build_ragas_dataset([{"question": " "}, {"question": "q", "ground_truth": "truth"},
                                     {"question": "broken"}], store=Store(), llm=LLM(), limiter=NoWait(), cache_path=path)
    assert records[0]["status"] == "error" and "question vide" in records[0]["error"]
    assert records[1]["status"] == "ok" and records[1]["contexts"] == [" ctx ", "second"]
    assert records[2]["status"] == "error" and "search failed" in records[2]["error"]
    assert path.exists()
    second = e.build_ragas_dataset([{"question": "q", "reference": "truth"}], reuse_cache=True,
                                  store=Store(), llm=LLM(), limiter=NoWait(), cache_path=path)
    assert second[0]["answer"] == "answer"
    monkeypatch.setattr(e, "_new_typed_agent", lambda model: (_ for _ in ()).throw(ImportError("optional")))
    fallback = e.build_ragas_dataset([{"question": "q2"}], store=Store(), llm=LLM(), limiter=NoWait(), cache_path=tmp_path/"fallback.jsonl")
    assert fallback[0]["status"] == "ok"


def test_build_uses_injected_typed_agent_and_empty_answer_is_error(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_EVAL_PYDANTIC_AI", "false")
    class Store:
        def search(self, *args, **kwargs): return [{"text": "ctx"}]
    class Agent:
        def run_sync(self, prompt): return SimpleNamespace(output=SimpleNamespace(answer="typed", sources=[]))
    rows = e.build_ragas_dataset([{"question": "q"}], store=Store(), llm=object(), agent=Agent(),
                                limiter=NoWait(), cache_path=tmp_path/"agent.jsonl")
    assert rows[0]["answer"] == "typed"
    class Empty:
        def generate_content(self, *args, **kwargs): return ""
    rows = e.build_ragas_dataset([{"question": "q2"}], store=Store(), llm=Empty(), limiter=NoWait(),
                                cache_path=tmp_path/"empty.jsonl")
    assert rows[0]["status"] == "error" and "réponse vide" in rows[0]["error"]


def test_new_typed_agent_explicit_and_fallback(monkeypatch):
    import sys
    import types
    class BaseModel: pass
    class Agent:
        def __init__(self, *args, **kwargs): self.args, self.kwargs = args, kwargs
    pydantic_ai = types.ModuleType("pydantic_ai"); pydantic_ai.__path__ = []; pydantic_ai.Agent = Agent
    models = types.ModuleType("pydantic_ai.models"); models.__path__ = []
    providers = types.ModuleType("pydantic_ai.providers"); providers.__path__ = []
    google_model = types.ModuleType("pydantic_ai.models.google")
    google_provider = types.ModuleType("pydantic_ai.providers.google")
    google_model.GoogleModel = lambda name, **kwargs: ("google-model", name, kwargs)
    google_provider.GoogleProvider = lambda **kwargs: ("google-provider", kwargs)
    monkeypatch.setitem(sys.modules, "pydantic_ai", pydantic_ai)
    monkeypatch.setitem(sys.modules, "pydantic_ai.models", models); monkeypatch.setitem(sys.modules, "pydantic_ai.providers", providers)
    monkeypatch.setitem(sys.modules, "pydantic_ai.models.google", google_model); monkeypatch.setitem(sys.modules, "pydantic_ai.providers.google", google_provider)
    agent = e._new_typed_agent("gemini-test")
    assert agent.args[0][0] == "google-model" and agent.kwargs["output_type"].__name__ == "RAGAnswer"
    # A failing explicit provider initialization exercises the backwards-compatible google: fallback.
    google_provider.GoogleProvider = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("provider"))
    fallback = e._new_typed_agent("m")
    assert fallback.args[0] == "google:m"


def test_classify_route_and_sql_helpers():
    assert e.classify_route("une question", mode="rag") == "rag"
    assert e.classify_route("q", mode="sql") == "sql"
    assert e.classify_route("combien de points ?") == "sql"
    assert e.classify_route("pourquoi et combien de points ?") == "hybrid"
    assert e.classify_route("une question", "catégorie hybride") == "hybrid"
    assert e.classify_route("une question", "statistiques") == "sql"
    with pytest.raises(ValueError, match="mode doit"): e.classify_route("q", mode="unknown")
    rendered = e.format_sql_context("SELECT 1", [{"v": "é"}])
    assert '"é"' in rendered and "Lignes retournées" in rendered
    assert "Erreur SQL" in e.format_sql_context("", [], "bad")
    class Runner:
        def run_sql_query(self, q): return {"rows": [{"x": 1}], "sql_generated": "select", "answer": "ok"}
    assert e._execute_sql("q", Runner()) == {"sql": "select", "rows": [{"x": 1}], "error": None, "answer": "ok"}
    class Asker:
        def ask(self, q): return {"sql": "s", "rows": [], "error": "oops"}
    assert e._execute_sql("q", Asker())["error"] == "oops"
    for agent in (object(), SimpleNamespace(ask=lambda q: "not dict")):
        with pytest.raises(TypeError): e._execute_sql("q", agent)


def test_build_routes_sql_hybrid_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_EVAL_PYDANTIC_AI", "false")
    class Store:
        def __init__(self): self.queries = []
        def search(self, q, **kwargs): self.queries.append(q); return [{"text": "rag ctx"}]
    class LLM:
        def generate_content(self, prompt, **kwargs): return "synthesized"
    class SQL:
        def ask(self, q): return {"sql": "SELECT points", "rows": [{"points": 4}], "answer": "four"}
    qa = [{"question": "count", "category": "NBA"}]
    store = Store()
    sql = e.build_ragas_dataset(qa, store=store, llm=LLM(), sql_agent=SQL(), mode="sql", limiter=NoWait(), cache_path=tmp_path/"sql.jsonl")
    assert sql[0]["status"] == "ok" and sql[0]["route_used"] == "sql" and sql[0]["answer"] == "four" and not store.queries
    hybrid = e.build_ragas_dataset([{"question": "why and count", "category": "hybride"}], store=store, llm=LLM(), sql_agent=SQL(), mode="hybrid", limiter=NoWait(), cache_path=tmp_path/"hybrid.jsonl")
    assert hybrid[0]["route_used"] == "hybrid" and "rag ctx" in hybrid[0]["contexts"][1]
    class BrokenSQL:
        def ask(self, q): raise RuntimeError("db down")
    fallback = e.build_ragas_dataset([{"question": "count"}], store=store, llm=LLM(), sql_agent=BrokenSQL(), mode="sql", limiter=NoWait(), cache_path=tmp_path/"fallback.jsonl")
    assert fallback[0]["route_used"] == "sql_fallback_rag" and "db down" in fallback[0]["sql_error"]
    class EmptySQL:
        def ask(self, q): return {"rows": [], "sql": "select"}
    empty = e.build_ragas_dataset([{"question": "count"}], store=store, llm=LLM(), sql_agent=EmptySQL(), mode="sql", limiter=NoWait(), cache_path=tmp_path/"empty-sql.jsonl")
    assert empty[0]["route_used"] == "sql_fallback_rag"
    assert e._cache_key("q", "c", "r", mode="sql", database="a") != e._cache_key("q", "c", "r", mode="sql", database="b")


def test_load_sql_agent_fallback_import_paths(monkeypatch):
    import sys
    import types
    package = types.ModuleType("database"); package.__path__ = []
    sqlmod = types.ModuleType("database.sql_tool")
    class SQLAgent:
        def __init__(self, engine=None): self.engine = engine
    sqlmod.NBASQLAgent = SQLAgent
    monkeypatch.setitem(sys.modules, "database", package); monkeypatch.setitem(sys.modules, "database.sql_tool", sqlmod)
    assert e._load_sql_agent("db.sqlite").engine == "db.sqlite"


def test_ragas_embeddings_and_judge_factory(monkeypatch):
    import sys
    import types
    core = types.ModuleType("langchain_core"); core.__path__ = []
    embmod = types.ModuleType("langchain_core.embeddings"); embmod.Embeddings = type("Embeddings", (), {})
    monkeypatch.setitem(sys.modules, "langchain_core", core); monkeypatch.setitem(sys.modules, "langchain_core.embeddings", embmod)
    monkeypatch.setattr(e.project_embeddings, "get_embeddings", lambda texts, kind: [[1.0, 2.0] for _ in texts])
    adapter = e._ragas_embeddings()
    assert adapter.embed_documents(["a", "b"]) == [[1.0, 2.0], [1.0, 2.0]]
    assert adapter.embed_query("q") == [1.0, 2.0]
    monkeypatch.setattr(config, "GEMINI_JUDGE_MODEL", "judge-model")
    seen = {}
    monkeypatch.setattr(e, "create_llm_client", lambda **kwargs: seen.update(kwargs) or "judge")
    assert e._create_judge_client() == "judge" and seen == {"temperature": 0, "model_name": "judge-model"}


def test_error_capture_and_first_ragas_error_variants():
    handler = e._RagasErrorCapture()
    handler.emit(logging.LogRecord("r", logging.WARNING, "", 1, "irrelevant", (), None))
    assert handler.errors == []
    record = logging.LogRecord("r", logging.WARNING, "", 1, "job failed", (), None)
    record.exc_info = (RuntimeError, RuntimeError("detail"), None)
    handler.emit(record)
    assert "detail" in handler.errors[0]
    assert e._first_ragas_error(None, pd.DataFrame(), ["observed"]) == "observed"
    assert e._first_ragas_error(None, pd.DataFrame({"some_error": [None, " detailed "]})) == " detailed "
    assert e._first_ragas_error(SimpleNamespace(errors=[["nested"]]), pd.DataFrame()) == "nested"
    assert e._first_ragas_error(SimpleNamespace(_errors=[{"x": "dict detail"}]), pd.DataFrame()) == "dict detail"
    assert e._first_ragas_error(SimpleNamespace(exceptions="flat"), pd.DataFrame()) == "f"
    assert e._first_ragas_error(None, pd.DataFrame()) is None


def test_validate_records_and_empty_evaluate():
    with pytest.raises(ValueError, match="absents"): e._validate_evaluation_records([{}])
    with pytest.raises(ValueError, match="question ou réponse vide"): e._validate_evaluation_records([{"question": "", "answer": "a", "contexts": ["c"]}])
    with pytest.raises(ValueError, match="aucun contexte"): e._validate_evaluation_records([{"question": "q", "answer": "a", "contexts": []}])
    assert list(e.evaluate([{"status": "error"}]).columns) == list(e.METRICS)
    with pytest.raises(ValueError, match="champs RAGAS"): e.evaluate([{"status": "ok"}])


def test_evaluate_reference_and_no_reference_categories(monkeypatch):
    calls = []
    def fake(**kwargs):
        calls.append(kwargs)
        if any(type(metric).__name__ == "ContextRecall" for metric in kwargs["metrics"]):
            return SimpleNamespace(to_pandas=lambda: pd.DataFrame({"context_recall": [0.6]}))
        return SimpleNamespace(to_pandas=lambda: pd.DataFrame({"faithfulness": [.9, .8], "answer_relevancy": [.8, .7],
                   "llm_context_precision_without_reference": [.7, .6]}))
    _install_ragas(monkeypatch, fake)
    monkeypatch.setattr(e, "_ragas_embeddings", lambda: object())
    result = e.evaluate([_good_record(), _good_record(question="q2", reference="")], judge="judge")
    assert result["context_precision"].tolist() == [.7, .6]
    assert result.loc[0, "context_recall"] == .6 and pd.isna(result.loc[1, "context_recall"])
    assert len(calls) == 2 and calls[0]["run_config"].kwargs["max_retries"] == 0
    assert calls[0]["llm"].obj == "judge"


def test_evaluate_all_references_and_legacy_precision(monkeypatch, caplog):
    calls = []
    def fake(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(to_pandas=lambda: pd.DataFrame({"faithfulness": [.1], "answer_relevancy": [.2],
                    "context_precision": [.3], "context_recall": [.4]}))
    _, metrics = _install_ragas(monkeypatch, fake)
    del metrics.LLMContextPrecisionWithoutReference
    monkeypatch.setattr(e, "_ragas_embeddings", lambda: object())
    scores = e.evaluate([_good_record()], judge="j")
    assert scores.iloc[0].tolist() == [.1, .2, .3, .4]
    assert len(calls) == 2


def test_evaluate_missing_metric_empty_scores_length_and_cleanup(monkeypatch):
    _install_ragas(monkeypatch, lambda **kwargs: SimpleNamespace(to_pandas=lambda: pd.DataFrame({"faithfulness": [.1]})))
    monkeypatch.setattr(e, "_ragas_embeddings", lambda: object())
    logger = logging.getLogger("ragas"); before = len(logger.handlers)
    with pytest.raises(ValueError, match="answer_relevancy"): e.evaluate([_good_record()], judge="j")
    assert len(logger.handlers) == before
    _install_ragas(monkeypatch, lambda **kwargs: SimpleNamespace(to_pandas=lambda: pd.DataFrame({"faithfulness": []})))
    with pytest.raises(ValueError, match="lignes de base"): e.evaluate([_good_record()], judge="j")


def test_evaluate_nan_and_score_error_reporting(monkeypatch, caplog):
    def fake(**kwargs):
        if any(type(metric).__name__ == "ContextRecall" for metric in kwargs["metrics"]):
            return SimpleNamespace(to_pandas=lambda: pd.DataFrame({"context_recall": [float("nan")]}))
        return SimpleNamespace(to_pandas=lambda: pd.DataFrame({"faithfulness": [float("nan")], "answer_relevancy": [.2], "context_precision": [.3]}), errors=[["evaluation exception"]])
    _install_ragas(monkeypatch, fake); monkeypatch.setattr(e, "_ragas_embeddings", lambda: object())
    with pytest.raises(RuntimeError, match="evaluation exception"): e.evaluate([_good_record()], judge="j")


def test_summary_compare_and_comparison_files(tmp_path):
    baseline = [{"category": "A", **{metric: .2 for metric in e.METRICS}},
                {"category": "B", **{metric: None for metric in e.METRICS}}]
    current = [{"category": "A", **{metric: .6 for metric in e.METRICS}}, {"category": "C", **{metric: .8 for metric in e.METRICS}}]
    summary = e._load_summary(baseline)
    assert summary["overall"]["faithfulness"] == pytest.approx(.2)
    path = tmp_path / "scores.json"
    path.write_text(json.dumps({"records": baseline}), encoding="utf-8")
    assert e._load_summary(path)["categories"].keys() == {"A", "B"}
    compared = e.compare_summaries(baseline, current)
    assert compared["overall_delta"]["faithfulness"] == pytest.approx(.5)
    assert set(compared["category_deltas"]) == {"A", "B", "C"}
    json_path, md_path = e._write_comparison(tmp_path / "results.json", pd.DataFrame(current), path)
    assert json_path.exists() and md_path.exists() and "Comparaison" in md_path.read_text(encoding="utf-8")
    assert e._load_summary({"overall": {"faithfulness": .2}, "categories": {}})["overall"]["faithfulness"] == .2


def test_write_results_merges_old_rows_and_clears_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SCORES_CSV", str(tmp_path / "scores.csv"))
    monkeypatch.setattr(config, "CATEGORY_SCORES_CSV", str(tmp_path / "categories.csv"))
    previous = pd.DataFrame([{"question": "old", "category": "A", "reference": "r", "status": "ok", "faithfulness": .9},
                             {"question": "failed-old", "category": "B", "reference": "", "status": "error", "faithfulness": .8}])
    previous.to_csv(config.SCORES_CSV, index=False)
    records = [_good_record(question="old", category="A", reference="r"),
               {"status": "error", "question": "failed-new", "category": "C", "answer": "", "contexts": []}]
    values = pd.DataFrame([{metric: float("nan") for metric in e.METRICS}])
    frame, count = e._write_results(records, values)
    old_row = frame.loc[frame.question == "old"].iloc[0]
    assert old_row.faithfulness == pytest.approx(.9)
    assert len(frame) == 3 and frame.loc[frame.status != "ok", list(e.METRICS)].isna().all().all()
    assert count >= 8 and Path(config.CATEGORY_SCORES_CSV).exists()
    assert {"route_used", "sql_generated", "sql_error"}.issubset(frame.columns)
    with pytest.raises(ValueError, match="lignes"): e._write_results(records, pd.DataFrame())


def test_write_results_legacy_headers_and_unreadable_previous(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(config, "SCORES_CSV", str(tmp_path / "legacy.csv"))
    monkeypatch.setattr(config, "CATEGORY_SCORES_CSV", str(tmp_path / "cat.csv"))
    pd.DataFrame([{"user_input": "untouched", "response": "a", "reference": "r", "faithfulness": .4}]).to_csv(config.SCORES_CSV, index=False)
    _, _ = e._write_results([_good_record(question="current")], pd.DataFrame([{metric: .5 for metric in e.METRICS}]))
    assert "untouched" in pd.read_csv(config.SCORES_CSV).question.tolist()
    Path(config.SCORES_CSV).write_text("\x00\x00bad", encoding="utf-8")
    _, _ = e._write_results([_good_record(question="again")], pd.DataFrame([{metric: .5 for metric in e.METRICS}]))


def test_parse_categories():
    assert e._parse_categories(None) is None
    assert e._parse_categories([]) is None
    assert e._parse_categories([" NBA, WNBA ", "nba,,"]) == {"nba", "wnba"}
    assert e._parse_categories([", ,"]) is None


def _mock_main(monkeypatch, tmp_path, records=None):
    monkeypatch.setattr(config, "SCORES_CSV", tmp_path / "out.csv")
    monkeypatch.setattr(config, "CATEGORY_SCORES_CSV", tmp_path / "cat.csv")
    monkeypatch.setattr(config, "SCORES_JSON", tmp_path / "out.json")
    captured = {}
    def load(path):
        captured["questions_path"] = path
        return [{"question": "count", "category": "NBA", "reference": "r"},
                {"question": "why", "category": "WNBA", "reference": ""}]
    monkeypatch.setattr(e, "load_qa_dataset", load)
    def build(rows, reuse_cache=False, **kwargs):
        captured["rows"], captured["reuse_cache"], captured["build_kwargs"] = rows, reuse_cache, kwargs
        return records or [_good_record(category="NBA"), _good_record(question="why", category="WNBA", reference="")]
    monkeypatch.setattr(e, "build_ragas_dataset", build)
    monkeypatch.setattr(e, "_create_judge_client", lambda: "judge")
    monkeypatch.setattr(e, "evaluate", lambda rows, judge=None: pd.DataFrame([{m: .5 for m in e.METRICS}, {m: .6 for m in e.METRICS}]))
    def fake_write_results(rows, scores):
        frame = pd.DataFrame(rows)
        for metric in e.METRICS:
            frame[metric] = [0.5] * len(frame)
        return frame, 0
    monkeypatch.setattr(e, "_write_results", fake_write_results)
    return captured


def test_main_cli_mode_categories_limit_resume_and_compare(monkeypatch, tmp_path, capsys):
    captured = _mock_main(monkeypatch, tmp_path)
    baseline = tmp_path / "baseline.json"; baseline.write_text("[]", encoding="utf-8")
    e.main(["--mode", "rag", "--questions", str(tmp_path/"q.csv"), "--categories", "nba,missing", "WNBA",
            "--limit", "1", "--resume", "--compare", str(baseline)])
    assert len(captured["rows"]) == 1 and captured["rows"][0]["category"] == "NBA"
    assert captured["reuse_cache"] is True and captured["build_kwargs"] == {}
    assert (tmp_path / "out.json").exists()
    assert (tmp_path / "out.comparison.json").exists() and (tmp_path / "out.comparison.md").exists()
    assert "Résumé" in capsys.readouterr().out


def test_main_hybrid_passes_database_mode(monkeypatch, tmp_path):
    captured = _mock_main(monkeypatch, tmp_path)
    db = tmp_path / "nba.sqlite"
    e.main(["--mode", "hybrid", "--db", str(db)])
    assert captured["build_kwargs"] == {"mode": "hybrid", "database": db}


def test_main_validation_no_success_judge_and_evaluation_errors(monkeypatch, tmp_path):
    with pytest.raises(SystemExit): e.main(["--limit", "-1"])
    captured = _mock_main(monkeypatch, tmp_path, records=[{"status": "error", "question": "q"}])
    with pytest.raises(RuntimeError, match="Aucune génération utilisable"): e.main([])
    _mock_main(monkeypatch, tmp_path)
    monkeypatch.setattr(e, "_create_judge_client", lambda: (_ for _ in ()).throw(ValueError("secret")))
    with pytest.raises(RuntimeError, match="Impossible de créer le juge"): e.main([])
    _mock_main(monkeypatch, tmp_path)
    monkeypatch.setattr(e, "evaluate", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("evaluation failed")))
    with pytest.raises(ValueError, match="evaluation failed"): e.main([])


def test_main_export_json_error_is_non_fatal(monkeypatch, tmp_path, caplog):
    _mock_main(monkeypatch, tmp_path)
    original = Path.write_text
    def broken(self, *args, **kwargs):
        if self == Path(config.SCORES_JSON): raise OSError("disk full")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "write_text", broken)
    e.main([])
    assert "Export JSON" in caplog.text
