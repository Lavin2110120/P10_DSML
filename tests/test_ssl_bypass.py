import os
import ssl
from src import ssl_bypass as s


def test_bypass_contract(monkeypatch):
    monkeypatch.setattr(s, '_PATCHED', False)
    monkeypatch.setattr(s, '_patch_ssl_module', lambda: None)
    monkeypatch.setattr(s, '_patch_urllib3', lambda: None)
    monkeypatch.setattr(s, '_patch_requests', lambda: None)
    monkeypatch.setattr(s, '_patch_httpx', lambda: None)
    monkeypatch.setattr(s, '_patch_aiohttp', lambda: None)
    s.apply_ssl_bypass()
    assert os.environ['PYTHONHTTPSVERIFY'] == '0' and s._PATCHED


def test_ssl_context_patch(monkeypatch):
    monkeypatch.setattr(s, '_PATCHED', False)
    s.apply_ssl_bypass()
    context = ssl.create_default_context()
    assert context.check_hostname is False and context.verify_mode == ssl.CERT_NONE


def test_public_alias(monkeypatch):
    called = []
    monkeypatch.setattr(s, 'apply_ssl_bypass', lambda: called.append(True))
    s.disable_ssl_verification(); assert called == [True]