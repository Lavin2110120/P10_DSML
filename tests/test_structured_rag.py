"""Offline contract tests for the structured RAG adapter."""
from __future__ import annotations

from types import SimpleNamespace

from src.llm import structured_rag as rag
from src.models import RAGAnswer


class GeminiStyleClient:
    def __init__(self, value="Réponse fondée"):
        self.value = value
        self.calls = []

    def generate_content(self, message, system_prompt=None):
        self.calls.append((message, system_prompt))
        return self.value


def test_source_chunks_defaults_aliases_and_invalid_sources(caplog):
    assert rag._source_chunks(None) == []
    chunks = rag._source_chunks(
        [
            {"text": "  Valid source  ", "source": "doc"},
            {"content": "legacy content", "metadata": {"chunk_index": 7}},
            {"text": "   "},
            None,
            {"text": "valid but invalid index", "chunk_index": -1},
        ]
    )
    assert len(chunks) == 2
    assert chunks[0].text == "Valid source"
    assert chunks[0].chunk_index == 0
    assert chunks[1].text == "legacy content"
    assert chunks[1].chunk_index == 1
    assert chunks[1].metadata["chunk_index"] == 7
    assert "ignorée" in caplog.text


def test_injected_gemini_client_receives_prompt_and_grounding_sources():
    sources = [{"text": "texte vérifiable", "source": "doc"}]
    client = GeminiStyleClient(123)

    answer = rag.generate_structured_answer("q", "context", sources, client)

    assert answer.answer == "123"
    assert answer.grounded and not answer.abstained
    assert answer.sources[0].source == "doc"
    assert client.calls == [
        ("Question : q\n\nContexte :\ncontext", rag.SYSTEM_PROMPT)
    ]


def test_missing_or_invalid_context_abstains_before_generation():
    client = GeminiStyleClient("generated despite unusable grounding")
    no_context = rag.generate_structured_answer(
        "q", "  ", [{"text": "source"}], client
    )
    invalid_sources = rag.generate_structured_answer(
        "q", "context", [{"text": "   "}], client
    )

    for answer in (no_context, invalid_sources):
        assert answer.answer == rag.ABSTENTION_MESSAGE
        assert not answer.grounded and answer.abstained
        assert answer.sources == []
    # Retrieval validation short-circuits before invoking the generation client.
    assert client.calls == []


def test_blank_generation_uses_fallback_and_keeps_valid_sources():
    answer = rag.generate_structured_answer(
        "q", "context", [{"text": "source"}], GeminiStyleClient("  ")
    )
    # Blank generations use the production abstention text; grounding metadata
    # still reflects the valid evidence that was supplied.
    assert answer.answer == 'Je ne dispose pas d’informations suffisamment pertinentes pour répondre à cette question.'
    assert answer.answer == rag.ABSTENTION_MESSAGE
    assert answer.abstained is False
    assert answer.grounded is True
    assert len(answer.sources) == 1


def test_default_agent_path_is_used_when_no_client_is_injected(monkeypatch):
    class Agent:
        def run_sync(self, prompt):
            assert "Question : q" in prompt
            assert "source" in prompt
            return SimpleNamespace(
                output=RAGAnswer(
                    answer="factory answer",
                    sources=[{"text": "source", "source": "doc"}],
                    grounded=True,
                    abstained=False,
                )
            )

    monkeypatch.setattr(rag, "_get_agent", lambda: Agent())
    answer = rag.generate_structured_answer(
        "q", "context", [{"text": "source", "source": "doc"}]
    )
    assert answer.answer == "factory answer"
    assert answer.grounded and not answer.abstained
    assert answer.sources[0].source == "doc"
