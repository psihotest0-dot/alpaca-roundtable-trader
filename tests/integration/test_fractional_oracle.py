"""The second run of the fractional trial (docs/fractional-paper-trial.md, section 7): the Oracle decides,
by the live loop's own rules, and the protection of the positions does not depend on it."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import pytest

from tests.fixtures.fakes import FakeStockClient
from tests.fixtures.news import news_item
from tests.fixtures.oracles import ScriptedOracle
from tests.integration.test_fractional_cycle import (
    NOW,
    THROUGH,
    SecondAccount,
    _entries,
    _events,
)
from tests.integration.test_fractional_cycle import make_cycle as make_cycle  # a fixture
from trading_system.domain.enums import OracleVerdict
from trading_system.domain.models import OracleDecision
from trading_system.fractional.report import build, format_report
from trading_system.oracle.recording import RecordingOracle
from trading_system.runtime.orchestrator import Orchestrator
from trading_system.runtime.question import SignalQuestion
from trading_system.storage.models import OracleDecisionModel
from trading_system.storage.news import open_news_store
from trading_system.storage.repositories import (
    AuditRepository,
    OracleDecisionRepository,
    SignalRepository,
)
from trading_system.strategy.config import RUNTIME_STRATEGY

APPROVE, VETO, HOLD = OracleVerdict.APPROVE, OracleVerdict.VETO, OracleVerdict.HOLD


class NoAnswer:
    name = "backend"

    def __init__(self) -> None:
        self.asked = 0

    def evaluate(self, request: Any) -> OracleDecision:
        self.asked += 1
        return OracleDecision(
            signal_id=request.signal.signal_id or "",
            verdict=HOLD,
            reason="timeout",
            provider="backend",
            failed=True,
            error_kind="timeout",
        )


@pytest.fixture
def ask(make_cycle: Any, session_factory: Any) -> Any:
    """A fractional loop that puts its signals to the given Oracle, answers recorded as in production."""

    def _make(oracle: Any, *, news: Any = None, **options: Any) -> Any:
        setup = make_cycle(**options)
        setup.cycle.question = SignalQuestion(
            settings=setup.cycle.settings,
            oracle=RecordingOracle(oracle, OracleDecisionRepository(session_factory)),
            signal_repo=SignalRepository(session_factory),
            audit_repo=AuditRepository(session_factory),
            strategy_config=RUNTIME_STRATEGY,
            news=news,
        )
        return setup

    return _make


def _move_price(setup: Any, factor: float) -> None:
    """The live price at `factor` times the last closed bar."""
    client = setup.cycle.data.client
    close = float(client._frames[15]["MSFT"]["close"].iloc[-1])
    client._live_prices["MSFT"] = close * factor


def _first_pass(setup: Any) -> Any:
    """The pass that finds the signal. What is left waiting is then given an hour: a real signal ends at
    the next quarter of the hour, which may be a second away when the tests happen to run."""
    report = _entries(setup)
    for held in setup.cycle._held.values():
        held.signal.expires_at = NOW + timedelta(hours=1)
    return report


# --------------------------------------------------------------------------- what the answer does


def test_an_approved_signal_is_bought_and_its_stop_placed(ask: Any, session_factory: Any) -> None:
    broker = SecondAccount()
    broker.fill_entries = True
    oracle = ScriptedOracle(APPROVE)
    setup = ask(oracle, broker=broker)

    report = _entries(setup)

    assert report.submitted == 1 and report.held == 0 and len(oracle.requests) == 1
    assert len(broker.stops("MSFT")) == 1
    (answer,) = _events(session_factory, "fractional_oracle")
    (entry,) = _events(session_factory, "fractional_entry")
    assert answer["verdict"] == "APPROVE" and answer["signal_id"] == entry["signal_id"]
    assert Decimal(entry["gross_after_pct"]) == pytest.approx(Decimal("0.04"), abs=Decimal("0.001"))
    with session_factory() as session:  # the model's words are kept, as for paper3
        (row,) = session.query(OracleDecisionModel).all()
        assert row.signal_id == entry["signal_id"] and row.reasoning == "scripted APPROVE"


class SlowOracle(ScriptedOracle):
    """Approves, and while it thinks `meanwhile` happens."""

    def __init__(self, meanwhile: Any) -> None:
        super().__init__(APPROVE)
        self.meanwhile = meanwhile

    def evaluate(self, request: Any) -> OracleDecision:
        self.meanwhile()
        return super().evaluate(request)


def test_the_entry_is_planned_on_the_price_after_the_answer(ask: Any, session_factory: Any) -> None:
    setup = ask(SlowOracle(lambda: _move_price(setup, 1.004)))
    asked_at = float(setup.cycle.data.client._live_prices["MSFT"])

    assert _entries(setup).submitted == 1

    (request,) = setup.broker.requests
    assert request.limit_price == pytest.approx(asked_at * 1.004 * 1.001, abs=0.011)
    (entry,) = _events(session_factory, "fractional_entry")
    assert float(entry["live_price"]) == pytest.approx(asked_at * 1.004)


@pytest.mark.parametrize("trouble", ["old", "unreadable", "far"])
def test_an_approved_signal_without_a_usable_price_waits_and_is_not_asked_about_again(
    ask: Any, trouble: str
) -> None:
    def meanwhile() -> None:
        client = setup.cycle.data.client
        if trouble == "old":
            client._live_age = timedelta(minutes=10)
        elif trouble == "unreadable":
            client._live_error = RuntimeError("no network")
        else:
            _move_price(setup, 1.2)

    oracle = SlowOracle(meanwhile)
    setup = ask(oracle)
    report = _first_pass(setup)
    assert (report.submitted, report.held, report.errors) == (0, 1, 0)
    assert setup.broker.requests == []

    client = setup.cycle.data.client
    client._live_age, client._live_error = timedelta(0), None
    _move_price(setup, 1.001)
    assert setup.cycle.revisit_held(NOW + timedelta(minutes=1)) == 1
    assert len(oracle.requests) == 1 and len(setup.broker.requests) == 1


def test_a_veto_ends_the_signal(ask: Any) -> None:
    oracle = ScriptedOracle(VETO)
    setup = ask(oracle)

    report = _first_pass(setup)

    assert report.submitted == 0 and report.held == 0 and report.errors == 0
    assert setup.cycle.revisit_held(NOW + timedelta(minutes=5)) == 0
    assert setup.broker.requests == [] and len(oracle.requests) == 1


def test_a_hold_waits_and_is_asked_about_again_only_when_the_price_has_come_back(ask: Any) -> None:
    oracle = ScriptedOracle(HOLD, APPROVE)
    setup = ask(oracle)
    _move_price(setup, 0.995)

    report = _first_pass(setup)
    assert report.held == 1 and report.submitted == 0

    # The same price, five minutes on: the model would only draw another answer
    assert setup.cycle.revisit_held(NOW + timedelta(minutes=5)) == 0
    assert len(oracle.requests) == 1
    _move_price(setup, 0.9995)
    assert setup.cycle.revisit_held(NOW + timedelta(minutes=2)) == 0  # too soon after the question
    assert len(oracle.requests) == 1
    assert setup.cycle.revisit_held(NOW + timedelta(minutes=5)) == 1
    assert len(oracle.requests) == 2 and len(setup.broker.requests) == 1
    assert setup.cycle._held == {}
    assert setup.cycle.revisit_held(NOW + timedelta(minutes=6)) == 0  # finished: not bought twice
    assert len(setup.broker.requests) == 1


def test_the_four_minutes_count_from_the_question_not_from_the_start_of_the_pass(ask: Any) -> None:
    oracle = ScriptedOracle(HOLD, APPROVE)
    setup = ask(oracle)
    _move_price(setup, 0.995)
    setup.cycle._clock = lambda: NOW + timedelta(seconds=80)  # the pass had taken that long
    _first_pass(setup)
    _move_price(setup, 1.0)

    setup.cycle.revisit_held(NOW + timedelta(seconds=260))  # 3 minutes after the question
    assert len(oracle.requests) == 1
    setup.cycle.revisit_held(NOW + timedelta(seconds=325))
    assert len(oracle.requests) == 2


def test_no_answer_is_never_a_yes_and_is_tried_on_every_tick(
    ask: Any, session_factory: Any
) -> None:
    oracle = NoAnswer()
    setup = ask(oracle)

    assert _first_pass(setup).held == 1
    setup.cycle.revisit_held(NOW + timedelta(minutes=1))
    setup.cycle.revisit_held(NOW + timedelta(minutes=2))

    assert oracle.asked == 3 and setup.broker.requests == []
    assert all(d["failed"] for d in _events(session_factory, "fractional_oracle"))


def test_an_oracle_that_raises_buys_nothing(ask: Any) -> None:
    setup = ask(ScriptedOracle(RuntimeError("boom")))

    assert _entries(setup).held == 1 and setup.broker.requests == []


def test_a_waiting_signal_ends_when_it_expires(ask: Any, session_factory: Any) -> None:
    oracle = ScriptedOracle(HOLD, APPROVE)
    setup = ask(oracle)
    _entries(setup)

    assert setup.cycle.revisit_held(NOW + timedelta(hours=2)) == 0

    assert len(_events(session_factory, "fractional_held_expired")) == 1
    assert setup.cycle._held == {} and setup.cycle.question._model_holds == {}
    assert len(oracle.requests) == 1 and setup.broker.requests == []


def test_a_signal_that_expires_while_the_model_thinks_is_not_bought(
    ask: Any, session_factory: Any
) -> None:
    setup = ask(ScriptedOracle(APPROVE))
    setup.cycle._clock = lambda: NOW + timedelta(hours=2)  # the answer took that long

    assert _entries(setup).submitted == 0

    assert setup.broker.requests == []
    (refusal,) = _events(session_factory, "fractional_refused")
    assert "expired while the Oracle was asked" in refusal["reason"]


# ------------------------------------------------------------------------- when it is not asked


def test_the_model_is_not_asked_when_there_is_no_place(ask: Any, session_factory: Any) -> None:
    broker = SecondAccount()
    for n in range(5):
        broker.add_position(f"P{n}", "0.1", "10")
    oracle = ScriptedOracle(APPROVE)
    setup = ask(oracle, broker=broker)

    assert _entries(setup).held == 0

    assert oracle.requests == [] and broker.requests == []
    (refusal,) = _events(session_factory, "fractional_refused")
    assert "Max open positions" in refusal["reason"]


def test_the_account_is_looked_at_again_after_the_answer(ask: Any, session_factory: Any) -> None:
    broker = SecondAccount()

    class Filling(ScriptedOracle):
        def evaluate(self, request: Any) -> OracleDecision:
            for n in range(5):  # the places are taken while the model thinks
                broker.add_position(f"P{n}", "0.1", "10")
            return super().evaluate(request)

    setup = ask(Filling(APPROVE), broker=broker)

    assert _entries(setup).submitted == 0
    assert broker.requests == []
    (refusal,) = _events(session_factory, "fractional_refused")
    assert "Max open positions" in refusal["reason"]


@pytest.mark.parametrize("missing", ["old", "unreadable"])
def test_an_unusable_price_keeps_the_signal_waiting(ask: Any, missing: str) -> None:
    oracle = ScriptedOracle(APPROVE)
    setup = ask(oracle)
    client: FakeStockClient = setup.cycle.data.client
    if missing == "old":
        client._live_age = timedelta(minutes=10)
    else:
        client._live_error = RuntimeError("no network")

    report = _first_pass(setup)
    assert report.held == 1 and report.errors == 0 and oracle.requests == []

    client._live_age, client._live_error = timedelta(0), None
    assert setup.cycle.revisit_held(NOW + timedelta(minutes=1)) == 1


def test_a_halt_stops_the_waiting_signals_too(ask: Any) -> None:
    oracle = ScriptedOracle(HOLD, APPROVE)
    setup = ask(oracle)
    _move_price(setup, 0.995)
    _first_pass(setup)
    _move_price(setup, 1.0)
    setup.halt.write_text("stopped", encoding="utf-8")

    assert setup.cycle.revisit_held(NOW + timedelta(minutes=5)) == 0
    assert len(oracle.requests) == 1 and setup.broker.requests == []


# ------------------------------------------------------------------------------- what it is told


def test_the_model_is_told_the_virtual_account_and_the_news(
    ask: Any, session_factory: Any, tmp_path: Any, db_url: str
) -> None:
    news = open_news_store(f"sqlite:///{(tmp_path / 'news.db').as_posix()}", db_url)
    news.save(
        [news_item(7, ["MSFT"], NOW - timedelta(hours=1), headline="Microsoft Opens a Store")],
        seen_at=NOW - timedelta(minutes=30),
    )
    broker = SecondAccount()
    broker.add_position("KO", "0.3", "60")
    broker.add_stop("KO", "0.3", "57.6")
    oracle = ScriptedOracle(VETO)
    setup = ask(oracle, broker=broker, news=news)

    _entries(setup)

    (request,) = oracle.requests
    assert request.context["equity"] == 500.0  # not the million the account holds
    assert request.context["open_positions"] == 1 and request.context["max_open_positions"] == 5
    assert [n.article_id for n in request.news] == [7]
    (facts,) = _events(session_factory, "oracle_facts")
    assert facts["symbol"] == "MSFT" and facts["news"] == 1 and facts["news_known"] is True
    assert _events(session_factory, "oracle_news")[0]["article_ids"] == [7]


def test_the_positions_are_protected_while_the_model_is_silent(ask: Any) -> None:
    broker = SecondAccount()
    broker.add_position("KO", "0.3", "60.00")
    setup = ask(NoAnswer(), broker=broker)

    setup.cycle.run_housekeeping(NOW)

    assert len(broker.stops("KO")) == 1


# ----------------------------------------------------------- a price already through the stop


def test_a_stop_refused_because_the_price_is_through_it_is_sold_at_once_when_open(
    make_cycle: Any, session_factory: Any
) -> None:
    broker = SecondAccount()
    broker.stop_error = THROUGH
    broker.add_position("SCHW", "0.215989", "92.49")  # we are told 92.49, Alpaca sees 87.185
    setup = make_cycle(broker=broker)

    setup.cycle.run_housekeeping(NOW)

    assert [type(r).__name__ for r in broker.requests] == ["StopOrderRequest", "MarketOrderRequest"]
    assert broker.positions == {} and setup.alerts.sent == []
    assert len(_events(session_factory, "fractional_stop_sold")) == 1


def test_a_sale_through_the_stop_that_did_not_go_out_is_tried_on_the_next_tick(
    make_cycle: Any,
) -> None:
    broker = SecondAccount()
    broker.stop_error = THROUGH
    broker.add_position("SCHW", "0.2", "92.49")
    setup = make_cycle(broker=broker)
    sell = setup.cycle._market_sell
    setup.cycle._market_sell = lambda *args: None  # waiting for something to let go

    setup.cycle.run_housekeeping(NOW)
    setup.cycle._market_sell = sell
    setup.cycle.run_housekeeping(NOW + timedelta(seconds=61))

    assert broker.positions == {}


def test_with_the_market_closed_it_waits_without_an_alarm_and_is_no_failure(
    make_cycle: Any, session_factory: Any
) -> None:
    broker = SecondAccount()
    broker.market_open = False
    broker.stop_error = THROUGH
    broker.add_position("SCHW", "0.215989", "92.49")
    setup = make_cycle(broker=broker)

    setup.cycle.run_housekeeping(NOW)
    setup.cycle.run_housekeeping(NOW + timedelta(minutes=1))  # not hammered
    assert len(broker.requests) == 1 and "SCHW" in broker.positions and setup.alerts.sent == []

    report = build(AuditRepository(session_factory), NOW)
    assert report.stops_refused == report.expected_refusals == 1
    assert report.unexplained_refusals == 0 and report.failures() == []
    assert "1 as expected" in format_report(report)


# -------------------------------------------------------------------------------- the report


def _second_run(audit: AuditRepository) -> datetime:
    """20 days and 15 approved entries of a run with the Oracle; the moment after them."""
    day = datetime(2026, 12, 28, 15, 0, tzinfo=timezone.utc)
    audit.record(
        "fractional_baseline",
        {"equity": "1000001", "budget": "500.0", "oracle": "active"},
        when=day,
    )
    for n in range(20):
        # Over 40 % by market value: ten full places that have risen
        audit.record(
            "fractional_cycle",
            {"skipped": None, "gross_pct": "0.4018"},
            when=day + timedelta(days=n),
        )
    for n in range(15):
        when = day + timedelta(hours=n)
        _question(audit, f"s{n}", "APPROVE", when)
        _entry(audit, f"s{n}", when)
    return day + timedelta(days=30)


def _question(audit: AuditRepository, signal: str, verdict: str, when: datetime) -> None:
    audit.record(
        "fractional_oracle",
        {"symbol": "KO", "signal_id": signal, "verdict": verdict, "failed": False},
        when=when,
    )


def _entry(audit: AuditRepository, signal: str, when: datetime, gross: str = "0.40") -> None:
    audit.record(
        "fractional_entry",
        {"symbol": "KO", "signal_id": signal, "gross_after_pct": gross},
        when=when,
    )


def test_a_rise_in_price_over_the_ceiling_does_not_fail_the_second_run(
    session_factory: Any,
) -> None:
    audit = AuditRepository(session_factory)
    end = _second_run(audit)
    _question(audit, "vetoed", "VETO", end)

    report = build(audit, end)
    text = format_report(report)

    assert report.enough and report.failures() == []
    assert "the Oracle decides" in text and "15 x APPROVE, 1 x VETO" in text
    assert "40.18%" in text and "criteria of operational readiness are met" in text


@pytest.mark.parametrize(
    "answers, gross, problem",
    [
        ([], "0.04", "without the Oracle's APPROVE"),
        (["HOLD"], "0.04", "without the Oracle's APPROVE"),
        (["VETO", "APPROVE"], "0.04", "without the Oracle's APPROVE"),
        (["APPROVE"], "0.401", "over 40%"),
    ],
)
def test_an_entry_against_the_rules_fails_the_second_run(
    session_factory: Any, answers: list[str], gross: str, problem: str
) -> None:
    audit = AuditRepository(session_factory)
    end = _second_run(audit)
    for n, verdict in enumerate(answers):
        _question(audit, "bad", verdict, end + timedelta(minutes=n))
    _entry(audit, "bad", end + timedelta(minutes=5), gross)

    (failure,) = build(audit, end + timedelta(days=1)).failures()

    assert problem in failure


def test_an_approval_after_the_entry_does_not_count(session_factory: Any) -> None:
    audit = AuditRepository(session_factory)
    end = _second_run(audit)
    _entry(audit, "late", end)
    _question(audit, "late", "APPROVE", end + timedelta(minutes=1))

    assert build(audit, end + timedelta(days=1)).entries_without_approval == 1


# -------------------------------------------------------------------------------- the wiring

KEYS = {"alpaca_api_key": "PKSECOND", "fractional_forbidden_key_id": "PKLIVE"}
ACTIVE = {
    "oracle_enabled": True,
    "oracle_provider": "backend",
    "oracle_mode": "active",
    "oracle_backend_token": "x" * 40,
}


@pytest.mark.parametrize(
    "change",
    [{"oracle_enabled": False}, {"oracle_mode": "shadow"}, {"oracle_provider": "null"}],
)
def test_the_loop_does_not_start_without_an_oracle_that_decides(
    make_settings: Any, change: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    def started(*_args: Any, **_options: Any) -> None:  # fail here, do not run for ever
        raise AssertionError("the loop was started")

    monkeypatch.setattr("trading_system.runtime.orchestrator.Runner", started)
    news = f"sqlite:///{(tmp_path / 'news.db').as_posix()}"
    settings = make_settings(**KEYS, **{**ACTIVE, **change}, news_database_url=news)

    with pytest.raises(RuntimeError, match="needs the Oracle to decide"):
        Orchestrator(settings).run_fractional(handle_signals=False)


def test_the_loop_is_built_with_the_question_and_its_baseline_says_so(
    make_settings: Any, session_factory: Any, tmp_path: Any
) -> None:
    news = f"sqlite:///{(tmp_path / 'news.db').as_posix()}"
    settings = make_settings(**KEYS, **ACTIVE, news_database_url=news)
    cycle = Orchestrator(settings).build_fractional_cycle()
    assert cycle.question.news is not None
    assert isinstance(cycle.question, SignalQuestion)
    assert cycle.question.oracle.name == "backend"  # not the shadow that says APPROVE to everything
    assert cycle.question.risk_engine is None and cycle.question.execution is None

    cycle.broker = SecondAccount()
    cycle.baseline_equity(NOW)
    assert _events(session_factory, "fractional_baseline")[0]["oracle"] == "active"


def test_the_question_only_asks(make_settings: Any) -> None:
    with pytest.raises(ValueError, match="nobody to ask"):
        SignalQuestion(
            settings=make_settings(),
            oracle=None,
            signal_repo=None,
            audit_repo=None,
            strategy_config=RUNTIME_STRATEGY,
        )
