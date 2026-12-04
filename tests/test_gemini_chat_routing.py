"""Tests unitaires offline du routage SQL/RAG dans database/GeminiChat.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


def _find_database_module(filename: str) -> Path:
    """Cherche database/<filename> parmi les parents du fichier de test."""
    test_file = Path(__file__).resolve()
    for parent in test_file.parents:
        candidate = parent / "app" / filename
        if candidate.is_file():
            return candidate
    searched = [str(parent / "app" / filename) for parent in test_file.parents]
    raise FileNotFoundError(
        f"Impossible de trouver app/{filename} en remontant depuis {test_file}. "
        f"Chemins vérifiés : {searched}"
    )


def _load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de créer un chargeur Python pour {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


GEMINI_CHAT_PATH = _find_database_module("GeminiChat.py")
gemini_chat = _load_module("GeminiChat_under_test", GEMINI_CHAT_PATH)


def _fake_rag(answer="Réponse RAG factice"):
    rag_answer = SimpleNamespace(answer=answer)
    rag_call = Mock(return_value=rag_answer)
    return rag_call, rag_answer


def test_statistical_question_is_routed_to_sql():
    sql_result = {"rows": [{"total_points": 120}], "error": None, "answer": "120 points"}
    sql_agent = Mock()
    sql_agent.ask.return_value = sql_result
    rag_fn, _ = _fake_rag()

    result = gemini_chat.route_question(
        "Combien de points au total ?", vector_store=object(), sql_agent=sql_agent, rag_fn=rag_fn
    )

    assert result["route"] == "sql"
    assert result["sql_result"] is sql_result
    assert result["answer"] == "120 points"
    sql_agent.ask.assert_called_once_with("Combien de points au total ?")
    rag_fn.assert_not_called()


def test_sql_error_or_empty_result_falls_back_to_rag():
    vector_store = object()
    for sql_result in (
        {"rows": [], "error": "erreur SQL", "answer": ""},
        {"rows": [], "error": None, "answer": ""},
    ):
        sql_agent = Mock()
        sql_agent.ask.return_value = sql_result
        rag_fn, rag_answer = _fake_rag()
        question = "Combien de points ?"

        result = gemini_chat.route_question(
            question, vector_store=vector_store, sql_agent=sql_agent, rag_fn=rag_fn
        )

        assert result["route"] == "rag"
        assert result["rag_answer"] is rag_answer
        assert result["answer"] == rag_answer.answer
        sql_agent.ask.assert_called_once_with(question)
        rag_fn.assert_called_once_with(
            question, vector_store=vector_store, top_k=None, min_score=None
        )


def test_narrative_question_uses_rag_without_calling_sql():
    sql_agent = Mock()
    rag_fn, rag_answer = _fake_rag("Résumé historique factice")
    vector_store = object()
    question = "Raconte l'histoire de la NBA."

    result = gemini_chat.route_question(
        question, vector_store=vector_store, sql_agent=sql_agent, rag_fn=rag_fn
    )

    assert result["route"] == "rag"
    assert result["rag_answer"] is rag_answer
    assert result["answer"] == "Résumé historique factice"
    sql_agent.ask.assert_not_called()
    rag_fn.assert_called_once_with(question, vector_store=vector_store, top_k=None, min_score=None)
