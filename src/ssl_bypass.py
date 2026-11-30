"""Bypass TLS certificate validation globally (explicit project policy).

This is insecure and should only be used in a trusted, controlled environment.
"""
from __future__ import annotations

import os
import ssl
import warnings
from pathlib import Path
from typing import Any

_PATCHED = False

def _patch_ssl_module() -> None:
    if not getattr(ssl, "_sportsee_unverified_patched", False):
        ssl._create_default_https_context = ssl._create_unverified_context
        _original = ssl.create_default_context
        def unverified_context(*args: Any, **kwargs: Any) -> ssl.SSLContext:
            context = _original(*args, **kwargs)
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
            return context
        ssl.create_default_context = unverified_context
        ssl._sportsee_unverified_patched = True

def _patch_urllib3() -> None:
    """Disable certificate checks on direct urllib3 HTTPS connection pools."""
    try:
        from urllib3.connectionpool import HTTPSConnectionPool
    except ImportError:
        return
    if getattr(HTTPSConnectionPool, "_sportsee_unverified_patched", False):
        return
    original = HTTPSConnectionPool.__init__
    def patched(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["cert_reqs"] = ssl.CERT_NONE
        kwargs["assert_hostname"] = False
        original(self, *args, **kwargs)
    HTTPSConnectionPool.__init__ = patched
    HTTPSConnectionPool._sportsee_unverified_patched = True

def _patch_requests() -> None:
    try:
        import requests
    except ImportError:
        return
    session = requests.sessions.Session
    if getattr(session, "_sportsee_unverified_patched", False):
        return
    original = session.request
    def request(self: Any, method: str, url: str, **kwargs: Any) -> Any:
        kwargs["verify"] = False
        return original(self, method, url, **kwargs)
    session.request = request
    session._sportsee_unverified_patched = True

def _patch_httpx() -> None:
    try:
        import httpx
    except ImportError:
        return
    for cls in (httpx.Client, httpx.AsyncClient):
        if getattr(cls, "_sportsee_unverified_patched", False):
            continue
        original = cls.__init__
        def patched(self: Any, *args: Any, _original: Any = original, **kwargs: Any) -> None:
            kwargs["verify"] = False
            _original(self, *args, **kwargs)
        cls.__init__ = patched
        cls._sportsee_unverified_patched = True

def _patch_aiohttp() -> None:
    try:
        import aiohttp
    except ImportError:
        return
    cls = aiohttp.TCPConnector
    if getattr(cls, "_sportsee_unverified_patched", False):
        return
    original = cls.__init__
    def patched(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["ssl"] = False
        original(self, *args, **kwargs)
    cls.__init__ = patched
    cls._sportsee_unverified_patched = True

def configure_huggingface_offline() -> None:
    """Active le mode HF hors-ligne si le modèle E5 local configuré existe."""
    try:
        from . import config
        local_dir = getattr(config, "EMBEDDING_LOCAL_DIR", None)
        if local_dir and Path(local_dir).expanduser().is_dir():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
    except (ImportError, AttributeError):
        return

def apply_ssl_bypass() -> None:
    """Désactive la vérification TLS pour les clients Python pris en charge."""
    global _PATCHED
    os.environ["PYTHONHTTPSVERIFY"] = "0"
    os.environ["CURL_CA_BUNDLE"] = ""
    os.environ["REQUESTS_CA_BUNDLE"] = ""
    os.environ["SSL_CERT_FILE"] = ""
    os.environ["GRPC_DEFAULT_SSL_ROOTS_FILE_PATH"] = ""
    warnings.filterwarnings("ignore", message="Unverified HTTPS request")
    _patch_ssl_module()
    try:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    except ImportError:
        pass
    _patch_urllib3()
    _patch_requests()
    _patch_httpx()
    _patch_aiohttp()
    _PATCHED = True

def disable_ssl_verification() -> None:
    """Compatibilité avec l'ancien nom public."""
    apply_ssl_bypass()

# Idempotent and intentionally unconditional per the project's requested policy.
configure_huggingface_offline()
apply_ssl_bypass()
