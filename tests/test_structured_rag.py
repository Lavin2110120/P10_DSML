"""Tests utilisateur hors ligne du RAG structuré (API actuelle)."""
from src.llm.structured_rag import _source_chunks, generate_structured_answer


class Client:
    def generate_content(self, message, system_prompt=None):
        assert "Question : q" in message
        assert system_prompt
        return "Réponse fondée"


def test_source_validation_and_defaults(caplog):
    chunks = _source_chunks([{"text": "source ok", "source": "a"}, {"text": ""}])
    assert len(chunks) == 1 and chunks[0].chunk_index == 0
    assert "ignorée" in caplog.text


def test_structured_answer_grounding_and_abstention():
    source = [{"text": "texte vérifiable", "source": "doc"}]
    answer = generate_structured_answer("q", "context", source, Client())
    assert answer.grounded and not answer.abstained
    assert answer.sources[0].source == "doc"  # une réponse fondée cite au moins une source

    abstain = generate_structured_answer("q", "", source, Client())
    assert not abstain.grounded and abstain.abstained and not abstain.sources
    assert "suffisamment" in abstain.answer


def test_blank_generation_fallback():
    class Empty:
        def generate_content(self, *args, **kwargs):
            return "  "

    answer = generate_structured_answer("q", "contexte", [{"text": "preuve"}], Empty())
    assert "suffisamment" in answer.answer
    assert answer.grounded and len(answer.sources) == 1


def test_new_retrieval_arguments_and_explicit_context():
    class Store:
        def search(self, query, *, top_k, min_score):
            assert (query, top_k, min_score) == ("question", 3, 0.25)
            return [{"text": "fait", "source": "doc"}]

    class EchoClient:
        def generate_content(self, message, **kwargs):
            assert "Contexte :\ntexte fourni" in message
            return " ok "

    result = generate_structured_answer(
        "question", "  texte fourni  ", client=EchoClient(),
        vector_store=Store(), top_k=3, min_score=0.25,
    )
    assert result.answer == "ok" and result.grounded and result.sources[0].source == "doc"
