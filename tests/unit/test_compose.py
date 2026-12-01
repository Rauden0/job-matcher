import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from jobmatcher.config import Settings

ROOT = Path(__file__).parents[2]
STACKS = {
    "deploy": (ROOT / "deploy" / "docker-compose.yml", ROOT / "deploy" / ".env.example"),
    "local": (ROOT / "docker-compose.yml", ROOT / ".env.example"),
}
# Every optional feature on, as an operator following deploy/README.md would have it.
EVERY_FEATURE = {
    "PUBLIC_BASE_URL": "https://jobs.example.cz",
    "GOOGLE_CLIENT_ID": "client-1.apps.googleusercontent.com",
    "GOOGLE_CLIENT_SECRET": "google-secret",
    "GITHUB_CLIENT_ID": "Iv1.github",
    "GITHUB_CLIENT_SECRET": "github-secret",
    "TURNSTILE_SECRET": "turnstile-secret",
    "TURNSTILE_SITE_KEY": "0x4AAAAAAA",
    "SESSION_SECRET": "s" * 32,
    "INGEST_TOKEN": "i" * 32,
    "METRICS_TOKEN": "m" * 32,
    "MCP_HTTP_TOKEN": "t" * 32,
}
VARIABLE = re.compile(r"\$\{(\w+)(?::?([-?])([^}]*))?\}")


def env_file(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    return {key.strip(): value.strip() for key, value in pairs}


def interpolate(value: Any, variables: dict[str, str]) -> str:
    def substitute(match: re.Match[str]) -> str:
        name, operator, fallback = match.groups()
        if variables.get(name):
            return variables[name]
        assert operator != "?", f"compose refuses to start without {name}"
        return fallback or ""

    return VARIABLE.sub(substitute, str(value))


def compose(stack: str) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(STACKS[stack][0].read_text(encoding="utf-8"))
    return loaded


def service_environments(stack: str) -> dict[str, dict[str, str]]:
    variables = {**env_file(STACKS[stack][1]), **EVERY_FEATURE}
    services = compose(stack)["services"]
    return {
        name: {
            **variables,
            **{k: interpolate(v, variables) for k, v in service.get("environment", {}).items()},
        }
        for name, service in services.items()
        if "env_file" in service
    }


def settings_from(environment: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("stack", "service"),
    [(stack, service) for stack in STACKS for service in service_environments(stack)],
)
def test_every_service_starts_with_every_optional_feature_on(
    stack: str, service: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = settings_from(service_environments(stack)[service], monkeypatch)
    if service == "api":
        assert settings.login_providers() == ["google", "github"]
        assert settings.turnstile_site_key


@pytest.mark.parametrize("stack", STACKS)
def test_only_the_outbox_relay_holds_the_broker_credentials(stack: str) -> None:
    configured = env_file(STACKS[stack][1])["AMQP_URL"]
    urls = {name: env["AMQP_URL"] for name, env in service_environments(stack).items()}

    assert urls.pop("outbox-relay") == configured
    assert set(urls.values()) == {"amqp://unused@localhost/"}


def test_both_stacks_cover_the_background_services() -> None:
    background = {"migrate", "worker", "outbox-relay", "retention", "batch-extract"}
    assert background <= set(service_environments("local"))
    assert background | {"reextract"} <= set(service_environments("deploy"))


@pytest.mark.parametrize("stack", STACKS)
def test_a_recreated_broker_finds_its_node_and_data(stack: str) -> None:
    """RabbitMQ stores everything under rabbit@<hostname>, and a container's default hostname
    changes with every recreate."""
    spec = compose(stack)
    broker = spec["services"]["rabbitmq"]
    node = broker.get("hostname") or broker.get("environment", {}).get("RABBITMQ_NODENAME")
    assert node and "$" not in node
    mounts = dict(reversed(volume.split(":")[:2]) for volume in broker.get("volumes", []))
    assert mounts.get("/var/lib/rabbitmq") in spec["volumes"]


@pytest.mark.parametrize("stack", STACKS)
def test_the_api_gets_longer_to_stop_than_uvicorn_waits_for_open_requests(stack: str) -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    command = re.search(r"^CMD (\[.*\])$", dockerfile, re.MULTILINE)
    assert command is not None
    arguments = json.loads(command.group(1))
    graceful_s = int(arguments[arguments.index("--timeout-graceful-shutdown") + 1])
    assert "--no-access-log" in arguments

    grace_period = compose(stack)["services"]["api"]["stop_grace_period"]
    assert int(grace_period.removesuffix("s")) > graceful_s
