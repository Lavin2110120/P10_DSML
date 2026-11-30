"""Vérifie l'adaptateur d'embeddings réellement exposé par l'évaluateur."""
def test_project_embeddings_adapter_is_defined():
    from src.evaluation.evaluate_ragas import _ragas_embeddings
    assert callable(_ragas_embeddings)
