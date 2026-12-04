from src import observability as o


def test_span_noop_and_normal_execution(monkeypatch):
    monkeypatch.setattr(o, '_logfire', None)
    with o.span('test', safe=True) as result: assert result is None

    class Manager:
        def __enter__(self): return 'trace'
        def __exit__(self, *args): return False

    class Logfire:
        def configure(self, **kwargs): pass
        def span(self, *args, **kwargs): return Manager()

    monkeypatch.setattr(o, '_logfire', Logfire()); monkeypatch.setattr(o, '_configured', False)
    with o.span('test') as result: assert result == 'trace'


def test_configure_failure_is_nonfatal(monkeypatch):
    class Bad:
        def configure(self, **kwargs): raise RuntimeError('offline')

    monkeypatch.setattr(o, '_logfire', Bad()); monkeypatch.setattr(o, '_configured', False)
    o.configure(); assert not o._configured


def test_span_is_context_manager():
    assert hasattr(o.span('inspection'), '__enter__')