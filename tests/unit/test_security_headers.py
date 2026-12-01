import base64
import hashlib
import re
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from jobmatcher.api import deps
from jobmatcher.api.main import CDN_SCRIPTS, create_app
from jobmatcher.api.middleware import API_CSP
from jobmatcher.config import get_settings


def _csp(header: str) -> dict[str, list[str]]:
    directives = (d.split() for d in header.split(";") if d.strip())
    return {d[0]: d[1:] for d in directives}


def test_page_csp_allows_only_its_own_inline_code_and_the_pinned_scripts() -> None:
    response = TestClient(create_app()).get("/")
    csp = _csp(response.headers["content-security-policy"])
    inline = re.findall(r"<script>(.*?)</script>", response.text, flags=re.DOTALL)
    digest = base64.b64encode(hashlib.sha256(inline[0].encode()).digest()).decode()

    assert csp["default-src"] == ["'none'"]
    assert csp["script-src"] == [*CDN_SCRIPTS, f"'sha256-{digest}'"]
    assert csp["connect-src"] == ["'self'"]
    assert csp["frame-ancestors"] == ["'none'"]
    for url in CDN_SCRIPTS:
        assert f'src="{url}"' in response.text


def test_api_responses_carry_security_headers() -> None:
    response = TestClient(create_app()).get("/healthz")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-frame-options"] == "DENY"
    assert _csp(response.headers["content-security-policy"])["default-src"] == ["'none'"]


def test_swagger_ui_keeps_working_without_the_api_csp() -> None:
    response = TestClient(create_app()).get("/docs")
    assert "content-security-policy" not in response.headers
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.fixture
def outside_development(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("AUTH_INSECURE_DEV", "false")
    monkeypatch.setenv("SESSION_SECRET", "s" * 32)
    monkeypatch.setenv("INGEST_TOKEN", "i" * 32)
    get_settings.cache_clear()
    deps.get_authenticator.cache_clear()
    yield
    get_settings.cache_clear()
    deps.get_authenticator.cache_clear()


@pytest.mark.parametrize("path", ["/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"])
def test_docs_and_schema_are_not_served_outside_development(
    outside_development: None, path: str
) -> None:
    response = TestClient(create_app()).get(path)
    assert response.status_code == 404
    assert response.headers["content-security-policy"] == API_CSP


def test_docs_and_schema_are_served_in_development() -> None:
    client = TestClient(create_app())
    assert client.get("/redoc").status_code == 200
    assert "/ingest/postings" in client.get("/openapi.json").json()["paths"]
