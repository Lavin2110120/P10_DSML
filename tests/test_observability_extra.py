from src import observability

def test_span_is_context_manager():
    assert hasattr(observability.span('inspection'),'__enter__')
