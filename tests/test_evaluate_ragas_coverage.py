"""Tests hors-ligne des helpers de reprise, cache et assemblage d'évaluation RAGAS."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from src import config
from src.evaluation import evaluate_ragas as e


class NoWait:
    def acquire(self): return None


def test_sliding_limiter_retry_and_secret_redaction(monkeypatch):
    now = [0.0]; waits = []
    def clock(): return now[0]
    def sleep(delay): waits.append(delay); now[0] += delay
    limiter = e.SlidingWindowRateLimiter(1, 2, clock, sleep)
    limiter.acquire(); limiter.acquire()
    assert waits == [pytest.approx(2.001)]
    with pytest.raises(ValueError): e.SlidingWindowRateLimiter(0)
    assert e._retry_delay(RuntimeError("429 retry_delay 3s"), 0, 1) == 3
    assert e._retry_delay(RuntimeError("RESOURCE_EXHAUSTED"), 2, 1) == 4
    assert e._retry_delay(RuntimeError("503 unavailable"), 0, 1) == 5
    assert e._retry_delay(RuntimeError("ordinary"), 0, 1) is None
    monkeypatch.setattr(config, "GEMINI_API_KEY", "secret-key")
    message = e._safe_error(RuntimeError("secret-key " + "AIza" + "0" * 30))
    assert "secret-key" not in message and "[CLÉ GOOGLE MASQUÉE]" in message


def test_call_retry_success_and_no_retry_for_permanent_error():
    limiter = NoWait(); attempts = [0]; waits = []
    def work():
        attempts[0] += 1
        if attempts[0] == 1: raise RuntimeError("503 unavailable")
        return 7
    assert e.call_with_retry(work, limiter, retries=2, sleep=waits.append) == 7
    assert waits == [5]
    with pytest.raises(ValueError): e.call_with_retry(lambda: (_ for _ in ()).throw(ValueError("bad")), limiter, retries=2, sleep=waits.append)


def test_generate_answer_agent_and_legacy_paths():
    class Agent:
        def run_sync(self, prompt):
            assert "Question : q" in prompt
            return SimpleNamespace(output=SimpleNamespace(answer=" typed ", sources=["s"]))
    answer = e._generate_answer("q", ["ctx"], "m", None, Agent(), NoWait(), 0, 1)
    assert answer == {"answer": "typed", "sources": ["s"]}
    class LLM:
        def generate_content(self, prompt, **kwargs):
            assert kwargs["temperature"] == 0.0
            return " legacy "
    answer = e._generate_answer("q", ["ctx"], "m", LLM(), None, NoWait(), 0, 1)
    assert answer == {"answer": "legacy", "sources": ["ctx"]}


def test_build_records_blank_cache_and_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_EVAL_PYDANTIC_AI", "false")
    monkeypatch.setattr(e.config, "SEARCH_K", 2)
    class Store:
        def load(self): self.loaded = True
        def search(self, question, **kwargs):
            if question == "broken": raise RuntimeError("search failed")
            return [{"content": "ctx"}, {"page_content": "second"}, {"text": " "}]
    class LLM:
        def generate_content(self, *args, **kwargs): return "answer"
    cache = tmp_path / "answers.jsonl"
    records = e.build_ragas_dataset([
        {"question": " "}, {"question": "q", "ground_truth": "truth"}, {"question": "broken"}
    ], store=Store(), llm=LLM(), limiter=NoWait(), cache_path=cache)
    assert records[0]["status"] == "error" and "question vide" in records[0]["error"]
    assert records[1]["status"] == "ok" and records[1]["contexts"] == ["ctx", "second"]
    assert records[2]["status"] == "error" and "search failed" in records[2]["error"]
    assert cache.exists()
    cached = e.build_ragas_dataset([{"question": "q", "reference": "truth"}], reuse_cache=True,
                                  store=Store(), llm=LLM(), limiter=NoWait(), cache_path=cache)
    assert cached[0]["answer"] == "answer"


def test_error_capture_validation_and_result_errors():
    handler = e._RagasErrorCapture()
    import logging
    record = logging.LogRecord("r", logging.WARNING, "", 1, "job failed", (), None)
    handler.emit(record)
    assert handler.errors == ["job failed"]
    assert e._first_ragas_error(None, pd.DataFrame(), handler.errors) == "job failed"
    assert e._first_ragas_error(None, pd.DataFrame({"error": ["details"]})) == "details"
    assert e._first_ragas_error(SimpleNamespace(errors=[["nested"]]), pd.DataFrame()) == "nested"
    with pytest.raises(ValueError, match="absents"):
        e._validate_evaluation_records([{}])
    with pytest.raises(ValueError, match="vide"):
        e._validate_evaluation_records([{"question": "", "answer": "a", "contexts": ["c"]}])
    with pytest.raises(ValueError, match="aucun contexte"):
        e._validate_evaluation_records([{"question": "q", "answer": "a", "contexts": []}])
    assert list(e.evaluate([{"status": "error"}]).columns) == list(e.METRICS)


def test_write_results_preserves_untouched_and_clears_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(e.config, "SCORES_CSV", str(tmp_path / "scores.csv"))
    monkeypatch.setattr(e.config, "CATEGORY_SCORES_CSV", str(tmp_path / "categories.csv"))
    old = pd.DataFrame([{"question": "old", "category": "A", "reference": "r", "status": "ok",
                         "faithfulness": .9, "answer_relevancy": .8, "context_precision": .7, "context_recall": .6}])
    old.to_csv(e.config.SCORES_CSV, index=False)
    records = [
        {"status": "ok", "question": "old", "category": "A", "reference": "r", "answer": "a", "contexts": ["c"]},
        {"status": "error", "question": "failed", "category": "B", "answer": "", "contexts": []},
    ]
    evaluation = pd.DataFrame([{metric: float("nan") for metric in e.METRICS}])
    frame, nan_count = e._write_results(records, evaluation)
    # The matching successful row is updated in place; only the unmatched old row would be preserved.
    assert len(frame) == 2 and frame.loc[frame.question == "old", "faithfulness"].iloc[0] == pytest.approx(.9)
    assert frame.loc[frame.question == "failed", list(e.METRICS)].isna().all().all()
    assert nan_count >= 4 and (tmp_path / "categories.csv").exists()
    with pytest.raises(ValueError, match="lignes"):
        e._write_results(records, pd.DataFrame())


def test_parse_categories():
    assert e._parse_categories(None) is None
    assert e._parse_categories([" NBA, WNBA ", "nba,,"] ) == {"nba", "wnba"}
