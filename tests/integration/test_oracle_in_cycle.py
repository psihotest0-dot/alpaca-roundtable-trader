"""The cycle acts on the Oracle's three answers (Phase 2.1a), with a scripted Oracle."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures.oracles import ScriptedOracle
from trading_system.domain.enums import OracleVerdict
from trading_system.domain.models import TradingState
from trading_system.storage.models import BrokerOrderModel, RiskDecisionModel
from trading_system.storage.repositories import StateRepository

RunCycle = Callable[..., SimpleNamespace]
APPROVE, VETO, HOLD = OracleVerdict.APPROVE, OracleVerdict.VETO, OracleVerdict.HOLD


class Held:
    """A run whose signal the model has just put on HOLD, with the price in the test's hands: `look`
    is a tick of the runner some minutes after the HOLD, at a price some percent from the closed bar."""

    def __init__(self, run: SimpleNamespace) -> None:
        self.run, self.start = run, datetime.now(timezone.utc)
        (held,) = run.cycle._held.values()
        self.close = float(held.bars_15m["AAPL"]["close"].iloc[-1])
        # A signal lives until the next quarter of an hour, which may be a minute away.
        self.expires_at = self.start + timedelta(minutes=30)
        held.signal = held.signal.model_copy(update={"expires_at": self.expires_at})

    def look(self, minutes: float, away_pct: float) -> int:
        self.run.client._live_prices["AAPL"] = self.close * (1 + away_pct / 100)
        ordered: int = self.run.cycle.revisit_held(self.start + timedelta(minutes=minutes))
        return ordered


def _orders(session_factory: Any) -> int:
    with session_factory() as session:
        return session.query(BrokerOrderModel).count()


def test_an_approve_lets_the_signal_through_to_an_order(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    oracle = ScriptedOracle(APPROVE)

    cycle = run_cycle(oracle=oracle)

    assert cycle.report.submitted == 1 and _orders(session_factory) == 1
    (request,) = oracle.requests
    assert request.signal.symbol == "AAPL" and "close" in request.technicals


class SlowOracle(ScriptedOracle):
    """Approves; `meanwhile` is what happens while it thinks."""

    def __init__(self, *answers: OracleVerdict) -> None:
        super().__init__(*answers)
        self.meanwhile: Callable[[], None] = lambda: None

    def evaluate(self, request: Any) -> Any:
        self.meanwhile()
        return super().evaluate(request)


def test_the_order_is_planned_on_the_price_after_the_answer_not_before_it(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    """The model takes up to ten seconds and the entry limit is 0.1 % above the price it is given."""
    oracle = SlowOracle(HOLD, APPROVE)
    cycle = run_cycle(oracle=oracle, live_price_factor=1.005)
    held = Held(cycle)

    def the_price_rises() -> None:
        cycle.client._live_prices["AAPL"] = held.close * 1.004

    oracle.meanwhile = the_price_rises
    assert held.look(5, 0.0) == 1

    with session_factory() as session:
        (order,) = session.query(BrokerOrderModel).all()
        assert float(order.limit_price) == pytest.approx(held.close * 1.004 * 1.001, abs=0.011)


def test_an_approved_signal_without_a_usable_price_waits_for_one(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    oracle = SlowOracle(HOLD, APPROVE, APPROVE)
    cycle = run_cycle(oracle=oracle, live_price_factor=1.005)
    held = Held(cycle)

    def the_price_goes_stale() -> None:
        cycle.client._live_age = timedelta(minutes=10)

    oracle.meanwhile = the_price_goes_stale
    assert held.look(5, 0.0) == 0 and _orders(session_factory) == 0
    assert len(cycle.cycle._held) == 1

    oracle.meanwhile = lambda: None
    cycle.client._live_age = timedelta(0)
    assert held.look(6, 0.0) == 1 and _orders(session_factory) == 1


def test_a_veto_ends_the_signal_and_it_is_not_asked_about_again(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    oracle = ScriptedOracle(VETO)
    cycle = run_cycle(oracle=oracle)

    ordered = cycle.cycle.revisit_held(datetime.now(timezone.utc))

    assert (cycle.report.submitted, cycle.report.held, ordered) == (0, 0, 0)
    assert len(oracle.requests) == 1  # a VETO is final for the signal
    # Risk took a first look before the Oracle was asked (and approved); that look is not
    # recorded, and the final evaluation never came: no risk decision is on record.
    assert _orders(session_factory) == 0 and len(cycle.decisions) == 1
    with session_factory() as session:
        assert session.query(RiskDecisionModel).count() == 0


@pytest.mark.parametrize("side", [1, -1])
def test_a_hold_is_asked_again_each_time_the_price_comes_back_towards_the_closed_bar(
    run_cycle: RunCycle, session_factory: Any, side: int
) -> None:
    oracle = ScriptedOracle(HOLD, HOLD, APPROVE)
    cycle = run_cycle(oracle=oracle, live_price_factor=1 + side * 0.009)
    assert (cycle.report.submitted, cycle.report.held) == (0, 1)
    held = Held(cycle)

    assert held.look(5, side * 0.6) == 0 and len(oracle.requests) == 2  # 0.9 -> 0.6: still HOLD
    # The step is counted from the last answer, not from the first one.
    assert held.look(10, side * 0.5) == 0 and len(oracle.requests) == 2
    assert _orders(session_factory) == 0
    assert held.look(11, side * 0.3) == 1  # 0.6 -> 0.3, now APPROVE: the order goes

    assert len(oracle.requests) == 3 and _orders(session_factory) == 1
    assert held.look(12, 0.0) == 0 and len(oracle.requests) == 3  # nothing left held
    assert cycle.cycle._held == {} and cycle.cycle._model_holds == {}


@pytest.mark.parametrize(
    ("at_hold", "later"),
    [
        (0.0, 0.0),  # a thin volume: the price sits at the closed bar and nothing can change
        (0.0, 0.7),  # the price runs away: less of a yes than before, not more
        (0.5, 0.5),
        (0.5, 0.35),  # back, but by less than the step
    ],
)
def test_a_hold_is_not_asked_again_on_the_same_facts(
    run_cycle: RunCycle,
    session_factory: Any,
    caplog: pytest.LogCaptureFixture,
    at_hold: float,
    later: float,
) -> None:
    """The bars of a signal never change while it lives. Asked again on the same facts, the model
    could only draw another answer, and an APPROVE by luck would be a real order (MRK, 2026-11-25)."""
    oracle = ScriptedOracle(HOLD, APPROVE)
    cycle = run_cycle(oracle=oracle, live_price_factor=1 + at_hold / 100)
    held = Held(cycle)

    with caplog.at_level("INFO"):
        ordered = [held.look(minutes, later) for minutes in (1, 5, 10, 14)]

    assert ordered == [0, 0, 0, 0] and _orders(session_factory) == 0
    assert len(oracle.requests) == 1 and len(cycle.cycle._held) == 1
    assert sum("stays on hold" in r.getMessage() for r in caplog.records) == 4
    assert len(cycle.decisions) == 1  # and risk is not asked for nothing either


def test_a_hold_is_not_asked_again_while_the_backend_would_repeat_it_from_its_cache(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    oracle = ScriptedOracle(HOLD, APPROVE)
    held = Held(run_cycle(oracle=oracle, live_price_factor=1.005))

    assert held.look(1, 0.0) == 0 and held.look(3, 0.0) == 0
    assert len(oracle.requests) == 1  # the price is back, but the answer would be the old one
    assert held.look(4.5, 0.0) == 1 and _orders(session_factory) == 1


def test_an_outage_after_a_hold_does_not_use_up_the_question(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    oracle = ScriptedOracle(HOLD, ConnectionError("lemonade is down"), APPROVE)
    held = Held(run_cycle(oracle=oracle, live_price_factor=1.005))

    assert held.look(5, 0.1) == 0 and len(oracle.requests) == 2  # no answer came
    assert held.look(6, 0.1) == 1 and _orders(session_factory) == 1  # asked at once again


def test_a_held_signal_that_expires_is_dropped_without_another_question(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    oracle = ScriptedOracle(HOLD)
    cycle = run_cycle(oracle=oracle)

    ordered = cycle.cycle.revisit_held(datetime.now(timezone.utc) + timedelta(minutes=45))

    assert ordered == 0 and len(oracle.requests) == 1 and _orders(session_factory) == 0
    assert cycle.cycle._held == {} and cycle.cycle._model_holds == {}


def test_an_oracle_that_raises_is_a_hold_not_a_veto(
    run_cycle: RunCycle,
    session_factory: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """H1. An Oracle that could not answer has said nothing about the signal: the signal waits,
    and the next answer counts. (A cached veto would have killed it for good.)"""
    oracle = ScriptedOracle(ConnectionError("lemonade is down"), APPROVE)
    with caplog.at_level("INFO"):
        cycle = run_cycle(oracle=oracle)

    assert (cycle.report.submitted, cycle.report.held) == (0, 1)
    assert any("(no answer)" in r.getMessage() for r in caplog.records)
    assert cycle.cycle.revisit_held(datetime.now(timezone.utc)) == 1
    assert _orders(session_factory) == 1


def test_nothing_is_asked_while_trading_is_halted(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    oracle = ScriptedOracle(HOLD, APPROVE)
    cycle = run_cycle(oracle=oracle)
    StateRepository(session_factory).save_state(
        TradingState(is_trading_halted=True, halt_reason="manual")
    )

    ordered = cycle.cycle.revisit_held(datetime.now(timezone.utc))

    assert ordered == 0 and len(oracle.requests) == 1  # it stays held, unasked
    assert len(cycle.cycle._held) == 1


def test_the_oracle_is_given_the_facts_to_judge_by(run_cycle: RunCycle) -> None:
    oracle = ScriptedOracle(APPROVE)

    cycle = run_cycle(oracle=oracle, live_price_factor=1.01)

    (request,) = oracle.requests
    assert request.live_price == cycle.live_price  # the price of right now, not of the bar
    assert {"close", "ema_fast", "ema_slow", "rsi", "atr", "hourly_trend_up"} <= set(
        request.technicals
    )
    assert len(request.recent_bars) == 12 and request.volume_ratio is not None
    assert request.context["open_positions"] == 0
    assert request.context["max_open_positions"] == 5
    assert request.context["stop_loss_pct"] == pytest.approx(4.0)
    assert request.context["daily_pnl_pct"] == 0.0


def test_a_signal_without_a_usable_price_is_not_put_to_the_oracle(
    run_cycle: RunCycle, session_factory: Any
) -> None:
    """The cheap check comes first. And an unusable price is not the end of the signal: a quiet
    symbol prints again, so the signal waits for the next tick."""
    oracle = ScriptedOracle()

    cycle = run_cycle(oracle=oracle, live_age_seconds=600)

    assert oracle.requests == [] and _orders(session_factory) == 0
    assert (cycle.report.submitted, cycle.report.held) == (0, 1)
