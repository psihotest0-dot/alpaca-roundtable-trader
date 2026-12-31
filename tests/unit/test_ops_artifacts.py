"""The files in ops/ (alert rules and a Grafana dashboard for the Go backend's Prometheus) and the
ports in compose.yaml, held against the code.

The rules and the dashboard are copied to the backend's repository by hand, so they can drift from the
metrics in two silent ways: a metric is renamed (the panel goes blank and the alert never fires), or a
rule names something that nobody sets. This test reads every `expr` and checks the metric names and
labels in it against what the process really publishes. The rules' behaviour is tested by promtool
(ops/prometheus/alpaca_alerts_test.yml, command in its header); here it is only checked that each rule
has a case that fires and a case that does not.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from prometheus_client import REGISTRY
from ruamel.yaml import YAML

from trading_system.config import Settings
from trading_system.fractional.report import SECOND_RUN_GROSS_CEILING
from trading_system.observability import metrics  # noqa: F401 - importing it registers the metrics

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "ops" / "prometheus" / "alpaca_alerts.yml"
RULE_TESTS = ROOT / "ops" / "prometheus" / "alpaca_alerts_test.yml"
DASHBOARD = ROOT / "ops" / "grafana" / "alpaca-trader.json"
COMPOSE = ROOT / "compose.yaml"


def yaml_load(text: str) -> Any:
    """Safe YAML (plain dicts and lists; anchors and `<<` merges resolved), pure Python."""
    return YAML(typ="safe", pure=True).load(text)


NAME = re.compile(r"\balpaca_[a-z0-9_]+")
SELECTOR = re.compile(r"(alpaca_[a-z0-9_]+)\s*\{([^}]*)\}")
MATCHER_LABEL = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:=~|!~|!=|=)")
GROUPING = re.compile(r"\b(?:by|without)\s*\(([^)]*)\)")
LEGEND_LABEL = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
# Labels that Prometheus puts on every scraped series: instance and job by itself, service by the
# `labels:` of the four targets in the backend's prometheus.yml (trader / observer / paper3 / fractional).
SCRAPE_LABELS = {"instance", "job", "service"}


def _published() -> dict[str, tuple[str, ...]]:
    """Every series name the process exposes (counters with `_total`), with the labels it carries."""
    out: dict[str, tuple[str, ...]] = {}
    for name, collector in REGISTRY._names_to_collectors.items():
        if name.startswith("alpaca_"):
            out[name] = tuple(getattr(collector, "_labelnames", ()))
    return out


def _expressions() -> list[tuple[str, str, str]]:
    """(where, expr, legend) for every rule and every dashboard target."""
    found: list[tuple[str, str, str]] = []
    rules = yaml_load(RULES.read_text(encoding="utf-8"))
    for group in rules["groups"]:
        for rule in group["rules"]:
            found.append((f"rule {rule['alert']}", rule["expr"], ""))
    dashboard = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            found.append(
                (f"panel '{panel['title']}'", target["expr"], target.get("legendFormat", ""))
            )
    return found


def test_the_published_names_are_what_the_artifacts_assume() -> None:
    published = _published()
    # Counters are exposed with _total; the not-wired registry is not exposed at all.
    assert "alpaca_heartbeat_timestamp_seconds" in published
    assert "alpaca_entries_errors_total" in published
    assert "alpaca_oracle_answers_total" in published
    assert "alpaca_runtime_health" not in published  # defined, set by nothing: not published


@pytest.mark.parametrize("where, expr, legend", _expressions())
def test_every_metric_and_label_in_an_expression_is_published(
    where: str, expr: str, legend: str
) -> None:
    published = _published()
    used = set(NAME.findall(expr))
    unknown = used - set(published)
    assert not unknown, f"{where} uses {sorted(unknown)}, which the bot does not publish"

    allowed = SCRAPE_LABELS.union(*(set(published[name]) for name in used))
    labels: set[str] = set()
    for _metric, selector in SELECTOR.findall(expr):
        labels.update(MATCHER_LABEL.findall(selector))
    for grouping in GROUPING.findall(expr):
        labels.update(part.strip() for part in grouping.split(",") if part.strip())
    labels.update(LEGEND_LABEL.findall(legend))
    stray = labels - allowed
    assert not stray, (
        f"{where} uses the label(s) {sorted(stray)}; {sorted(used)} carry {sorted(allowed)}"
    )


# Series that only the trading loops (trader, paper3 and fractional) ever set. The observer exports them too, at 0
# for good (an unlabelled gauge is exported from the first scrape, before anything sets it), so an
# expression that reads one without a filter on the trading loops alerts on, or draws, a 0 that means
# "never set": a timestamp of 0 looks infinitely stale, an equity of 0 looks like a wiped account.
TRADING_LOOPS_ONLY = (
    "alpaca_account_equity",
    "alpaca_account_peak_equity",
    "alpaca_active_positions",
    "alpaca_gross_exposure",
    "alpaca_unprotected_positions",
    "alpaca_trading_halted",
    "alpaca_protection_check_timestamp_seconds",
    "alpaca_reconcile_timestamp_seconds",
)


# The filters that keep the observer out: one trading loop, or a list of them.
LOOP_FILTER = re.compile(
    r'service\s*(=\s*"(trader|paper3|fractional)"|=~\s*"trader\|paper3(\|fractional)?")'
)


@pytest.mark.parametrize("where, expr, legend", _expressions())
def test_a_series_only_the_trading_loops_set_is_read_with_their_filter(
    where: str, expr: str, legend: str
) -> None:
    for name in TRADING_LOOPS_ONLY:
        for use in re.finditer(r"\b" + name + r"\b(\{[^}]*\})?", expr):
            assert LOOP_FILTER.search(use.group(1) or ""), (
                f"{where} reads {name} without a filter on the trading loops: the observer exports it "
                "as 0"
            )
            # Nothing in the fractional loop reconciles orders: there this number is a 0 for good
            if name == "alpaca_reconcile_timestamp_seconds":
                assert "fractional" not in use.group(1), where


def test_the_safety_rules_watch_paper3_and_fractional_too() -> None:
    """Both hold real paper positions: one of theirs without a stop must reach the owner like one of the
    trader's. The fractional trial had no metrics and no rule until 2026-12-27."""
    rules = yaml_load(RULES.read_text(encoding="utf-8"))
    by_name = {rule["alert"]: rule for group in rules["groups"] for rule in group["rules"]}
    for name, loops in {
        "AlpacaUnprotectedPositions": "trader|paper3|fractional",
        "AlpacaTradingHalted": "trader|paper3|fractional",
        "AlpacaProtectionCheckStale": "trader|paper3|fractional",
        "AlpacaReconcileStale": "trader|paper3",
    }.items():
        assert f'service=~"{loops}"' in by_name[name]["expr"], name
        assert "$labels.service" in by_name[name]["annotations"]["description"], name
    assert by_name["AlpacaUnprotectedPositions"]["labels"]["severity"] == "critical"


def test_every_dashboard_expression_names_a_metric_of_the_bot_or_up() -> None:
    """A panel that reads nothing of ours (a typo that happens to be a valid query) is a blank panel."""
    for where, expr, _legend in _expressions():
        assert NAME.search(expr) or expr.startswith("up{"), f"{where} reads no series of the bot"


def test_the_dashboard_is_a_well_formed_provisioned_dashboard() -> None:
    dashboard = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    assert dashboard["uid"] == "alpaca-trader" and dashboard["title"]
    ids = [p["id"] for p in dashboard["panels"]]
    assert len(ids) == len(set(ids)), "panel ids must be unique"
    for panel in dashboard["panels"]:
        grid = panel["gridPos"]
        assert 0 <= grid["x"] and grid["x"] + grid["w"] <= 24, panel["title"]
        if panel["type"] != "row":
            assert panel["targets"], f"panel '{panel['title']}' has no query"
            assert panel.get("description"), (
                f"panel '{panel['title']}' says nothing of what it shows"
            )
    # Overlap check: two panels must not claim the same cells.
    cells: set[tuple[int, int]] = set()
    for panel in dashboard["panels"]:
        grid = panel["gridPos"]
        for x in range(grid["x"], grid["x"] + grid["w"]):
            for y in range(grid["y"], grid["y"] + grid["h"]):
                assert (x, y) not in cells, f"panel '{panel['title']}' overlaps another"
                cells.add((x, y))


def test_every_rule_has_a_promtool_case_that_fires_and_one_that_does_not() -> None:
    """The backend does not accept a rule without a test. The behaviour itself is promtool's to check."""
    rules = yaml_load(RULES.read_text(encoding="utf-8"))
    names = {rule["alert"] for group in rules["groups"] for rule in group["rules"]}
    fires: set[str] = set()
    quiet: set[str] = set()
    for case in yaml_load(RULE_TESTS.read_text(encoding="utf-8"))["tests"]:
        for check in case["alert_rule_test"]:
            (fires if check["exp_alerts"] else quiet).add(check["alertname"])
    assert fires == names, f"rules without a firing case: {sorted(names - fires)}"
    assert quiet == names, f"rules without a case that stays quiet: {sorted(names - quiet)}"


def test_every_rule_has_a_severity_and_text_for_a_human() -> None:
    rules = yaml_load(RULES.read_text(encoding="utf-8"))
    for group in rules["groups"]:
        for rule in group["rules"]:
            assert rule["labels"]["severity"] in {"info", "warning", "critical"}, rule["alert"]
            assert rule["annotations"]["summary"] and rule["annotations"]["description"], rule[
                "alert"
            ]


# --- compose.yaml ---------------------------------------------------------------------------


def _compose() -> dict[str, Any]:
    services: dict[str, Any] = yaml_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    return services


def test_only_the_four_loops_publish_a_port_and_only_on_the_hosts_loopback() -> None:
    """/metrics has no password: it must be reachable from this PC only. 127.0.0.1 in the mapping is
    what keeps Docker from publishing it on every interface."""
    published = {
        name: service["ports"] for name, service in _compose().items() if service.get("ports")
    }
    assert published == {
        "trader": ["127.0.0.1:9101:9100"],
        "observe": ["127.0.0.1:9102:9100"],
        "paper3": ["127.0.0.1:9103:9100"],
        "fractional": ["127.0.0.1:9104:9100"],
    }


def test_the_loops_serve_metrics_on_all_interfaces_inside_their_container() -> None:
    """The host cannot reach a container's 127.0.0.1, so inside it the server must listen on 0.0.0.0;
    the mapping above is what limits it to the host's loopback."""
    for name in ("trader", "observe", "paper3", "fractional"):
        env = _compose()[name]["environment"]
        assert str(env["METRICS_ENABLED"]).lower() == "true", name
        assert env["METRICS_HOST"] == "0.0.0.0", name
        assert str(env["METRICS_PORT"]) == "9100", name
    for name in ("data", "news", "forward", "backup"):
        env = _compose()[name].get("environment", {})
        assert "METRICS_ENABLED" not in env, f"{name} has no loop to measure"


def test_who_reaches_the_oracle_and_only_paper3_and_fractional_obey_it() -> None:
    """The backend's token goes to the four services that ask the model, and to nobody else. Two of
    them are in shadow mode (the default, `${ORACLE_MODE:-shadow}`): the model is heard and not obeyed.
    paper3 is in ACTIVE mode on purpose (owner's decision of 2026-11-21, docs/paper-third-account.md,
    section 7), and so is fractional in its second run (owner, 2026-12-24, docs/fractional-paper-trial.md,
    section 7): their entries wait for the model's word. Their three settings are written out, not read from
    .env, so that an Oracle switched off or in shadow there cannot leave them trading without the model
    while it looks as if the model were in the loop. Going back to shadow is a decision, and this test
    is where it has to be made on purpose."""
    services = _compose()
    holders = {
        name
        for name, service in services.items()
        if any(str(key).startswith("ORACLE_") for key in service.get("environment", {}))
    }
    assert holders == {"trader", "observe", "paper3", "fractional"}
    for name in ("trader", "observe"):
        env = services[name]["environment"]
        assert env["ORACLE_MODE"] == "${ORACLE_MODE:-shadow}", name
        assert env["ORACLE_BACKEND_TOKEN"], name
    for name in ("paper3", "fractional"):
        env = services[name]["environment"]
        assert env["ORACLE_MODE"] == "active", name
        assert str(env["ORACLE_ENABLED"]).lower() == "true", name
        assert env["ORACLE_PROVIDER"] == "backend", name
        assert env["ORACLE_BACKEND_URL"] and env["ORACLE_BACKEND_TOKEN"], name
    # Nobody has an id of its own on the wire (owner, 2026-11-21): the backend caches and journals by
    # signal_id alone, and trader trades the same 55 stocks as paper3, so the three callers share one
    # verdict per signal. The option exists in the code (ORACLE_SIGNAL_ID_SUFFIX) and stays off; turning
    # it on for any service is a decision to be recorded in docs/paper-third-account.md, section 7.
    for name in holders:
        assert "ORACLE_SIGNAL_ID_SUFFIX" not in services[name]["environment"], name


def test_each_program_that_asks_the_oracle_has_a_name_of_its_own() -> None:
    """They share one token: without the names the backend's journal cannot tell whose question a row is,
    and one of them that stopped hides behind the others (2026-12-27). They are the `service` labels of
    Prometheus, so that one name means one program everywhere."""
    services = _compose()
    names = {
        name: service["environment"]["ORACLE_CALLER_NAME"]
        for name, service in services.items()
        if "ORACLE_CALLER_NAME" in service.get("environment", {})
    }
    assert names == {
        "trader": "trader",
        "observe": "observer",
        "paper3": "paper3",
        "fractional": "fractional",
    }


def test_the_second_fractional_run_has_ten_places_and_the_ceiling_its_report_judges_by() -> None:
    """Ten places of 4 % need a ceiling of 40 %; with the old 20 % the sixth would never be bought. The
    report's ceiling is written in the code, so that a change here alone cannot move the criterion."""
    env = _compose()["fractional"]["environment"]
    places, ceiling = int(env["MAX_OPEN_POSITIONS"]), float(env["MAX_GROSS_EXPOSURE_PCT"])
    size = Settings.model_fields["position_size_pct"].default
    assert env["FRACTIONAL_EXIT"] == "trailing"  # a stop without a target, the same section
    assert places == 10
    assert ceiling == SECOND_RUN_GROSS_CEILING == pytest.approx(places * size)


def test_the_two_active_loops_keep_databases_of_their_own_and_all_three_are_archived() -> None:
    """The answers of an active loop must not enter the shadow sample `judge-oracle` reads in trading.db,
    and the second fractional run must not mix with the first one, which is kept there."""
    services = _compose()
    urls = {
        name: services[name]["environment"]["DATABASE_URL"]
        for name in ("trader", "paper3", "fractional")
    }
    assert urls == {
        "trader": "sqlite:///./var/trading.db",
        "paper3": "sqlite:///./var/paper3.db",
        "fractional": "sqlite:///./var/fractional2.db",
    }
    for name in ("paper3", "fractional"):
        command = services[name]["command"][-1]
        assert f"alembic -x db_url={urls[name]} upgrade head" in command, name
        archive = f"--database-url {urls[name]} --name {urls[name].split('/')[-1][:-3]}"
        assert archive in services["backup"]["command"][-1], name


def test_only_the_bars_nobody_needs_any_more_are_deleted() -> None:
    """trading.db also holds what the data service keeps for the backtest, and the observer's store
    is what the registered experiments are judged on."""
    services = _compose()
    kept = {
        name: int(service["environment"]["LIVE_BARS_KEEP_DAYS"])
        for name, service in services.items()
        if "LIVE_BARS_KEEP_DAYS" in service.get("environment", {})
    }
    assert kept == {"trader": 400, "paper3": 90}
    command = " ".join(services["data"]["command"])
    for_the_backtest = int(re.search(r"fetch-history --days (\d+)", command).group(1))
    assert kept["trader"] > for_the_backtest + 30


def test_the_loops_that_record_the_signal_context_and_only_they_get_the_earnings_key() -> None:
    services = _compose()
    environments = {name: service.get("environment", {}) for name, service in services.items()}
    recorders = {name for name, env in environments.items() if "SIGNAL_CONTEXT_ENABLED" in env}
    assert recorders == {"trader", "observe", "paper3"}
    for name, env in environments.items():
        if name in recorders:
            assert env["FINNHUB_API_KEY"] == "${FINNHUB_API_KEY:-}", name  # never the key itself
        else:
            assert "FINNHUB_API_KEY" not in env, name


def test_trader_and_paper3_trade_the_same_list_because_they_share_one_verdict_per_signal() -> None:
    """paper3 shares the backend's cache with trader (no ORACLE_SIGNAL_ID_SUFFIX). That is sound only
    while both ask about the same signals, i.e. while they have the same watchlist; if one of them gets
    another list, the shared verdicts stop being the same experiment and the decision of 2026-11-21
    (docs/paper-third-account.md, section 7) has to be taken again."""
    services = _compose()
    presets = {
        name: services[name]["environment"].get("WATCHLIST_PRESET") for name in ("trader", "paper3")
    }
    assert presets["trader"] and presets["trader"] == presets["paper3"], presets


def test_the_dashboard_shows_the_accounts_and_their_safety_numbers() -> None:
    panels = [expr for where, expr, _legend in _expressions() if where.startswith("panel")]
    for name in ("alpaca_account_equity", "alpaca_active_positions", "alpaca_gross_exposure"):
        assert any(name + '{service="paper3"}' in expr for expr in panels), name
        assert any(name + '{service="trader"}' in expr for expr in panels), name
        assert any(name + '{service="fractional"}' in expr for expr in panels), name
    for name, loops in {
        "alpaca_unprotected_positions": "trader|paper3|fractional",
        "alpaca_protection_check_timestamp_seconds": "trader|paper3|fractional",
        "alpaca_reconcile_timestamp_seconds": "trader|paper3",
    }.items():
        assert any(name + f'{{service=~"{loops}"}}' in expr for expr in panels), name
