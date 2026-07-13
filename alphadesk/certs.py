"""Corporate-network TLS support.

Many corporate networks (TLS-inspecting proxies) re-sign outbound HTTPS with
an internal root CA that lives in the OS trust store but NOT in the certifi
bundle Python libraries use. That breaks yfinance (curl_cffi), requests
(EDGAR, news), and huggingface model downloads with errors like:
    curl: (60) SSL certificate problem: unable to get local issuer certificate

Fix, without disabling verification: export the Windows ROOT/CA stores to PEM,
append them to the certifi bundle, and point the standard environment
variables at the merged file:
    REQUESTS_CA_BUNDLE (requests/urllib3), CURL_CA_BUNDLE (curl_cffi/yfinance),
    SSL_CERT_FILE (ssl/httpx)

Set ALPHADESK_AUTO_CA=0 to disable, or pre-set any of those env vars yourself
(pre-set values are always respected).
"""
from __future__ import annotations

import os
import ssl
import sys
from pathlib import Path

_ENV_VARS = ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE")
_configured = False


def _windows_store_pems() -> list[str]:
    pems: list[str] = []
    for store in ("ROOT", "CA"):
        try:
            for der, encoding, _trust in ssl.enum_certificates(store):
                if encoding == "x509_asn":
                    pems.append(ssl.DER_cert_to_PEM_cert(der))
        except Exception:
            continue
    return pems


def configure_certificates(data_dir: Path) -> str | None:
    """Build the merged CA bundle once per process and export env vars.

    Returns the bundle path when configured, else None. Never raises: on any
    failure the process simply keeps the default certifi behaviour.
    """
    global _configured
    if _configured:
        return os.environ.get("REQUESTS_CA_BUNDLE")
    _configured = True

    if os.environ.get("ALPHADESK_AUTO_CA", "1").lower() in ("0", "false", "no"):
        return None
    if any(os.environ.get(v) for v in _ENV_VARS):
        return None  # user already manages CA bundles
    if not sys.platform.startswith("win"):
        return None  # OS store export implemented for Windows only

    try:
        import certifi

        base = Path(certifi.where()).read_text(encoding="utf-8")
        extra = _windows_store_pems()
        if not extra:
            return None
        bundle = data_dir / "ca-bundle.pem"
        data_dir.mkdir(parents=True, exist_ok=True)
        content = base + "\n" + "\n".join(extra)
        # Rewrite only when changed so the file stays stable across runs.
        if not bundle.exists() or bundle.read_text(encoding="utf-8") != content:
            bundle.write_text(content, encoding="utf-8")
        for var in _ENV_VARS:
            os.environ.setdefault(var, str(bundle))
        return str(bundle)
    except Exception:
        return None
