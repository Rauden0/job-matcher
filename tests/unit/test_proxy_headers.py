from pathlib import Path

import httpx
import pytest
import yaml
from fastapi import FastAPI, Request
from pydantic import SecretStr
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from jobmatcher.api import deps, main
from jobmatcher.config import Settings

PROXY = "172.31.10.10"
DEPLOY_COMPOSE = Path(__file__).parents[2] / "deploy" / "docker-compose.yml"


def behind_proxy(peer: str) -> httpx.AsyncClient:
    app = FastAPI()

    @app.get("/whoami")
    async def whoami(request: Request) -> str:
        return deps.client_address(request)

    wrapped = ProxyHeadersMiddleware(app, trusted_hosts=PROXY)
    transport = httpx.ASGITransport(app=wrapped, client=(peer, 40000))
    return httpx.AsyncClient(transport=transport, base_url="http://api")


async def test_client_address_behind_trusted_proxy_is_the_forwarded_client() -> None:
    async with behind_proxy(PROXY) as client:
        response = await client.get("/whoami", headers={"X-Forwarded-For": "203.0.113.7"})
    assert response.json() == "203.0.113.7"


async def test_two_hops_key_on_the_address_nginx_hands_on_not_on_a_forged_first_hop() -> None:
    # The TLS edge appends the visitor to whatever the visitor sent; job-matcher-web's nginx
    # resolves the visitor from the edge (real_ip) and hands on that one address. Should a
    # client's own entry still come first, uvicorn reads from the right and stops there.
    async with behind_proxy(PROXY) as client:
        first = await client.get("/whoami", headers={"X-Forwarded-For": "6.6.6.6, 203.0.113.7"})
        second = await client.get("/whoami", headers={"X-Forwarded-For": "6.6.6.6, 198.51.100.9"})
    assert first.json() == "203.0.113.7"
    assert second.json() == "198.51.100.9"


async def test_client_address_from_untrusted_peer_ignores_forwarded_header() -> None:
    async with behind_proxy("172.31.10.200") as client:
        response = await client.get("/whoami", headers={"X-Forwarded-For": "203.0.113.7"})
    assert response.json() == "172.31.10.200"


async def test_client_address_behind_proxy_keys_ipv6_clients_by_their_64() -> None:
    async with behind_proxy(PROXY) as client:
        response = await client.get("/whoami", headers={"X-Forwarded-For": "2001:db8:1:2:3::9"})
    assert response.json() == "2001:db8:1:2::/64"


def test_deploy_compose_trusts_only_the_web_proxy() -> None:
    compose = yaml.safe_load(DEPLOY_COMPOSE.read_text(encoding="utf-8"))
    environment = compose["services"]["api"]["environment"]
    assert environment["FORWARDED_ALLOW_IPS"] == "${WEB_PROXY_IP:?set WEB_PROXY_IP}"


def test_deploy_compose_gives_the_llm_key_only_to_extraction() -> None:
    services = yaml.safe_load(DEPLOY_COMPOSE.read_text(encoding="utf-8"))["services"]
    with_key = {
        name
        for name, service in services.items()
        if "env_file" in service and service.get("environment", {}).get("LLM_API_KEY") != ""
    }
    assert with_key == {"api", "batch-extract", "reextract"}


def settings(forwarded_allow_ips: str, insecure_dev: bool = False) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        forwarded_allow_ips=forwarded_allow_ips,
        auth_insecure_dev=insecure_dev,
        ingest_token=SecretStr("i" * 32),
    )


@pytest.mark.parametrize("value", ["*", "172.31.10.10, *", "0.0.0.0/0", "::/0"])
def test_api_refuses_to_trust_every_peer_outside_development(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "get_settings", lambda: settings(value))
    with pytest.raises(ValueError, match="FORWARDED_ALLOW_IPS trusts every peer"):
        main.create_app()


@pytest.mark.parametrize(
    ("value", "insecure_dev"),
    [("172.31.10.10", False), ("172.31.10.10,127.0.0.1", False), ("", False), ("*", True)],
)
def test_api_accepts_the_proxy_address_or_anything_in_development(
    value: str, insecure_dev: bool
) -> None:
    deps.check_forwarded_allow_ips(settings(value, insecure_dev))
