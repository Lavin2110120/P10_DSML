import os
from src import ssl_bypass as s

def test_bypass_contract(monkeypatch):
    monkeypatch.setattr(s,'_PATCHED',False)
    monkeypatch.setattr(s,'_patch_ssl_module',lambda:None)
    monkeypatch.setattr(s,'_patch_urllib3',lambda:None)
    monkeypatch.setattr(s,'_patch_requests',lambda:None)
    monkeypatch.setattr(s,'_patch_httpx',lambda:None)
    monkeypatch.setattr(s,'_patch_aiohttp',lambda:None)
    s.apply_ssl_bypass()
    assert os.environ['PYTHONHTTPSVERIFY']=='0' and s._PATCHED
