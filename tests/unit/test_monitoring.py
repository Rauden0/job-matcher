import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).parents[2]
DEPLOY = ROOT / "deploy"
METRICS_SERVICES = ("worker", "outbox-relay", "batch-extract", "reextract")


def load(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def alerts() -> dict[str, dict[str, Any]]:
    return {
        rule["alert"]: rule
        for group in load(DEPLOY / "alerts.yml")["groups"]
        for rule in group["rules"]
    }


def scrape_targets(config: dict[str, Any]) -> set[str]:
    targets: set[str] = set()
    for job in config["scrape_configs"]:
        for static in job.get("static_configs", []):
            targets.update(static["targets"])
        for dns in job.get("dns_sd_configs", []):
            targets.update(f"{name}:{dns['port']}" for name in dns["names"])
    return targets


def mounts(service: dict[str, Any]) -> dict[str, str]:
    """Container path -> bind-mounted host path for the ./ sources."""
    pairs = (volume.split(":")[:2] for volume in service.get("volumes", []))
    return {target: source for source, target in pairs if source.startswith("./")}


def test_every_alert_but_the_heartbeat_pages() -> None:
    severities = {name: rule["labels"]["severity"] for name, rule in alerts().items()}
    assert severities.pop("Watchdog") == "heartbeat"
    assert set(severities.values()) == {"page"}


def test_a_paging_alert_mutes_the_heartbeat() -> None:
    config = load(DEPLOY / "alertmanager.yml")
    [heartbeat] = [r for r in config["route"]["routes"] if r["receiver"] == "heartbeat"]
    assert heartbeat["matchers"] == ['alertname="Watchdog"']
    assert {
        "source_matchers": ['severity="page"'],
        "target_matchers": ['alertname="Watchdog"'],
    } in (config["inhibit_rules"])
    [ping] = next(r for r in config["receivers"] if r["name"] == "heartbeat")["webhook_configs"]
    assert ping["send_resolved"] is False


def test_every_alert_has_a_firing_unit_test_with_its_annotations() -> None:
    rules = alerts()
    fired: set[str] = set()
    for group in load(DEPLOY / "alerts.test.yml")["tests"]:
        for case in group["alert_rule_test"]:
            for expected in case["exp_alerts"]:
                fired.add(case["alertname"])
                summary = rules[case["alertname"]]["annotations"]["summary"]
                if "{{" not in summary:
                    assert expected["exp_annotations"] == {"summary": summary}
    assert fired == set(rules)


def test_prometheus_scrapes_every_service_that_serves_metrics() -> None:
    services = load(DEPLOY / "docker-compose.yml")["services"]
    targets = scrape_targets(load(DEPLOY / "prometheus.yml"))
    for name in METRICS_SERVICES:
        port = services[name]["environment"]["METRICS_PORT"]
        assert f"{name}:{port}" in targets, name
    assert "api:8000" in targets


def test_both_prometheus_instances_load_the_alert_rules() -> None:
    for compose, config, rules in (
        (DEPLOY / "docker-compose.yml", DEPLOY / "prometheus.yml", "./alerts.yml"),
        (ROOT / "docker-compose.yml", ROOT / "prometheus.yml", "./deploy/alerts.yml"),
    ):
        [rule_file] = load(config)["rule_files"]
        assert mounts(load(compose)["services"]["prometheus"])[rule_file] == rules


def test_ci_ships_every_file_the_deploy_stack_mounts_and_the_restore_script() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    services = load(DEPLOY / "docker-compose.yml")["services"]
    mounted = {Path(s).name for service in services.values() for s in mounts(service).values()}
    shipped = mounted | {"docker-compose.yml", "restore-erasures.sql"}
    upload = workflow.split("Upload compose")[1].split("- name:")[0]
    uploaded = set(re.findall(r"deploy/([\w.-]+\.(?:yml|sql))", upload))
    copied = set(re.findall(r"copy /Y deploy\\([\w.-]+\.(?:yml|sql))", workflow))
    assert mounted
    assert shipped <= uploaded
    assert shipped <= copied
    assert all((DEPLOY / name).is_file() for name in shipped)
