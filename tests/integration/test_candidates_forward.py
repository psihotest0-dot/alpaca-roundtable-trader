"""The judge of the strategy candidates (research/candidates.py): counts only until the minimum, one
look per sample, the four conditions of docs/strategy-research-plan.md section 12.1 -- on signals and
bars made up with a known truth. The recording side is tested with the observer (test_oracle_observer.py)."""

import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from statistics import mean
from typing import Any, Iterable
from unittest.mock import patch

import pandas as pd
import pytest
from alpaca.data.timeframe import TimeFrame

from tests.fixtures.sessions import weekday_open
from trading_system.backtest.shadow import SignalToPlay, play_out
from trading_system.cli import main
from trading_system.domain.enums import SignalDirection
from trading_system.domain.models import StrategySignal
from trading_system.research import candidates as module
from trading_system.research.candidates import (
    CANDIDATES,
    CONTROL,
    CYCLE_EVENT,
    JUDGEMENT_EVENT,
    MIN_RUN_DAYS,
    MIN_TRADES,
    format_candidates,
    journal_signal,
    judge_candidates,
)
from trading_system.research.anatomy import SPLITS
from trading_system.research.context import SIGNAL_CONTEXT
from trading_system.risk.entry_plan import build_entry_plan
from trading_system.storage.repositories import AuditRepository
from trading_system.storage.research import open_observe_store

UTC = timezone.utc
BASE = datetime(
    2026, 11, 9, 5, 0, tzinfo=UTC
)  # a Monday, midnight in New York: day d is one New York date
NOW = datetime(2027, 1, 15, tzinfo=UTC)  # long after the last signal (maturity is 14 days)
LATE, SESSION = CANDIDATES[1], CANDIDATES[0]
DAYS = 45


@pytest.fixture
def observe_store(tmp_path: Path, db_url: str) -> Any:
    return open_observe_store(f"sqlite:///{(tmp_path / 'observe.db').as_posix()}", db_url)


class World:
    """Signals journalled as the observer journals them, and the bars that follow them. Every signal
    has a symbol of its own unless one is given, so the one-trade-per-symbol rule stays out of the way."""

    def __init__(self, session_factory: Any, observe_store: Any, settings: Any) -> None:
        self.audit = AuditRepository(session_factory)
        self.store, self.settings = observe_store, settings
        self.count = 0

    def signal(
        self,
        strategies: tuple[str, ...],
        *,
        day: int,
        growth: float,
        symbol: str | None = None,
        slot: int = 0,
        days_ago: int | None = None,
        closed_at: datetime | None = None,
    ) -> str:
        """One signal under each strategy named, on one symbol. `growth`: the price moves by this much
        each bar after the entry; 0.0002 over the 120 bars given is about +2.4 %, short of the target, so
        the trade is still open at the end of the data and is valued at the last close."""
        self.count += 1
        symbol = symbol or f"S{self.count:04d}"
        closed = BASE + timedelta(days=day, minutes=15 * slot)
        if days_ago is not None:
            closed = NOW - timedelta(days=days_ago)
        if closed_at is not None:
            closed = closed_at
        for strategy in strategies:
            signal = StrategySignal(
                version=f"{strategy}-1",
                symbol=symbol,
                timeframe="15m",
                closed_bar_timestamp=closed,
                direction=SignalDirection.LONG,
            )
            journal_signal(self.audit, strategy, signal, closed + timedelta(minutes=1))
        self._bars(symbol, closed, growth)
        return symbol

    def _bars(self, symbol: str, closed: datetime, growth: float) -> None:
        entry = pd.Timestamp(closed) + pd.Timedelta(minutes=15)
        index = pd.date_range(
            entry - pd.Timedelta(hours=3), periods=12 + 120, freq="15min", tz="UTC"
        )
        closes = [100.0] * 12
        for _ in range(120):
            closes.append(closes[-1] * (1 + growth))
        series = pd.Series(closes, index=index)
        opens = series.shift(1).fillna(100.0)
        frame = pd.DataFrame(
            {
                "open": opens,
                "high": pd.concat([opens, series], axis=1).max(axis=1) * 1.0001,
                "low": pd.concat([opens, series], axis=1).min(axis=1) * 0.9999,
                "close": series,
                "volume": 1000.0,
            },
            index=index.rename("timestamp"),
        )
        self.store.replace(symbol, "15m", frame, adjustment="all", fetched_at=NOW)

    def run_days(self, days: int = DAYS, start: datetime = BASE) -> None:
        """A pass of the observer on each of `days` days (the marker, even without a signal)."""
        for day in range(days):
            self.audit.record(
                CYCLE_EVENT, {"bar_start": "x", "errors": 0}, when=start + timedelta(days=day)
            )

    def judge(self, when: datetime = NOW) -> Any:
        return judge_candidates(self.audit, self.store, self.settings, when)

    def looks(self) -> list[dict[str, Any]]:
        return [
            d
            for _, d in self.audit.events(
                JUDGEMENT_EVENT, datetime(2000, 1, 1, tzinfo=UTC), NOW + timedelta(days=1)
            )
        ]

    def fill(
        self,
        candidate: str = LATE,
        *,
        trades: int = MIN_TRADES,
        good: float = 0.0002,
        control_extra: int = MIN_TRADES,
        bad: float = -0.0002,
    ) -> None:
        """`trades` signals of the candidate (the control has the same ones) plus `control_extra`
        signals only the control has, going `bad`; spread over the 45 days. The candidate trades are
        slightly different from each other so that they have a spread."""
        for i in range(trades):
            jitter = 0.00005 * ((i % 5) - 2) / 2
            self.signal((candidate, CONTROL), day=i % DAYS, growth=good + jitter, slot=i // DAYS)
        for i in range(control_extra):
            jitter = 0.00005 * ((i % 5) - 2) / 2
            self.signal((CONTROL,), day=i % DAYS, growth=bad + jitter, slot=i // DAYS)


@pytest.fixture
def world(session_factory: Any, observe_store: Any, make_settings: Any) -> World:
    return World(session_factory, observe_store, make_settings())


def _result(j: Any, name: str = LATE) -> Any:
    return next(r for r in j.results if r.name == name)


# ------------------------------------------------------------------- what was registered


def test_the_numbers_in_the_code_are_the_ones_registered_before_the_first_signal() -> None:
    assert (module.MIN_TRADES, module.MIN_RUN_DAYS, module.MATURITY) == (
        150,
        40,
        timedelta(days=14),
    )
    assert (module.FIRST_LOOK_T, module.SECOND_LOOK_T) == (2.2, 2.5)
    assert (module.DIFFERENCE_T, module.DAILY_T, module.MAX_LOOKS) == (1.0, 1.5, 2)
    assert CANDIDATES == ("trend_cross_session", "trend_cross_session_late")
    assert CONTROL == "trend_cross"
    # Section 14 (variant 19): one candidate more, with its own bar (three are looked at in all).
    assert module.NEW_CANDIDATES == ("dip_in_uptrend",)
    assert module.RECORDED == CANDIDATES + module.NEW_CANDIDATES
    assert module.LOOK_T == {
        "trend_cross_session": (2.2, 2.5),
        "trend_cross_session_late": (2.2, 2.5),
        "dip_in_uptrend": (2.4, 2.7),
    }


# --------------------------------------------------------------------------- no peeking


def test_below_the_minimum_only_counts_are_shown_and_no_return_is_computed(world: World) -> None:
    world.fill(trades=MIN_TRADES - 1)
    world.run_days()

    with patch.object(module, "_detail", side_effect=AssertionError("computed a return")):
        j = world.judge()

    r = _result(j)
    assert (r.signals, r.trades, r.verdict, r.detail) == (149, 149, "no verdict", None)
    assert "Nothing is computed below the minimum" in r.reason
    assert world.looks() == []


def test_too_few_days_run_is_counts_only_however_many_trades(world: World) -> None:
    world.fill()
    world.run_days(MIN_RUN_DAYS - 1)

    with patch.object(module, "_detail", side_effect=AssertionError("computed a return")):
        r = _result(world.judge())

    assert r.verdict == "no verdict" and r.detail is None and r.trades == MIN_TRADES
    assert f"over {MIN_RUN_DAYS - 1} trading days" in r.reason


def test_each_candidate_is_judged_on_its_own_count(world: World) -> None:
    world.fill(LATE)  # enough
    for i in range(20):  # the other one: far too few
        world.signal((SESSION,), day=i, growth=0.0002)
    world.run_days()

    j = world.judge()

    assert _result(j, LATE).detail is not None
    assert _result(j, SESSION).verdict == "no verdict" and _result(j, SESSION).trades == 20


def test_the_added_candidate_counts_its_trading_days_from_its_own_first_pass(world: World) -> None:
    DIP = "dip_in_uptrend"
    world.fill(DIP)  # enough trades
    world.run_days()  # forty days of passes that did not run it (the marker has no name of it)
    for day in range(10):  # ...and ten days of passes that did
        world.audit.record(
            CYCLE_EVENT,
            {"bar_start": "x", "errors": 0, DIP: 1},
            when=BASE + timedelta(days=DAYS + day),
        )

    r = _result(world.judge(), DIP)

    assert r.verdict == "no verdict" and r.detail is None
    assert "over 10 trading days" in r.reason  # not 50: the days before it was run do not count
    assert world.looks() == []
    # the pair of 12.1 keeps counting every day of passes, as registered
    assert _result(world.judge(), LATE).verdict == "no verdict"
    assert f"over {DAYS + 10} trading days" in _result(world.judge(), LATE).reason


def test_the_added_candidate_is_held_to_t_2_4_and_the_pair_to_2_2(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    DIP = "dip_in_uptrend"
    for candidate in (LATE, DIP):
        world.fill(candidate)
    for day in range(DAYS):  # passes that ran the added candidate on all forty-five days
        world.audit.record(
            CYCLE_EVENT, {"bar_start": "x", "errors": 0, DIP: 1}, when=BASE + timedelta(days=day)
        )
    bars: list[float] = []
    real = module._verdict

    def spy(detail: Any, bar: float) -> tuple[str, str]:
        bars.append(bar)
        return real(detail, bar)

    monkeypatch.setattr(module, "_verdict", spy)

    j = world.judge()

    assert _result(j, LATE).detail is not None and _result(j, DIP).detail is not None
    # one look each, first look: the pair at 2.2 (section 12.1), the added one at 2.4 (section 14)
    assert sorted(bars) == [2.2, 2.4]
    assert {d["candidate"]: d["look"] for d in world.looks()} == {LATE: 1, DIP: 1}


# ------------------------------------------------------------------------------ the verdict


def test_a_clear_improvement_helps_and_the_look_is_journalled_once(world: World) -> None:
    world.fill()
    world.run_days()

    j = world.judge()

    r = _result(j)
    assert r.verdict == "helps" and r.detail is not None
    assert r.detail.mean > 0.01 and r.detail.difference > 0.005 and r.detail.t >= 2.2
    assert (
        r.detail.open_trades == MIN_TRADES
    )  # no level was reached: valued at the last close, counted
    (look,) = world.looks()
    assert look["candidate"] == LATE and look["look"] == 1 and look["verdict"] == "helps"
    assert "LOOK" in format_candidates(j)
    # the other candidate had no signals: counts only, and no look of its own
    assert _result(j, SESSION).verdict == "no verdict"

    again = _result(world.judge())  # the same sample cannot be looked at twice
    assert again.looks_before == 1 and again.verdict == "no verdict" and again.detail is None
    assert len(world.looks()) == 1


def test_no_better_than_the_control_is_not_shown_to_help(world: World) -> None:
    world.fill(control_extra=0)  # the control has exactly the candidate's signals
    world.run_days()

    r = _result(world.judge())

    assert r.verdict == "not shown to help"
    assert "difference to the control" in r.reason and "mean net trade" not in r.reason


def test_a_candidate_that_loses_money_is_not_shown_to_help(world: World) -> None:
    world.fill(good=-0.0002, bad=-0.0004)  # better than the control, but below zero

    world.run_days()
    r = _result(world.judge())

    assert r.verdict == "not shown to help" and "mean net trade" in r.reason
    assert "difference to the control" not in r.reason  # that condition held


def test_a_gain_that_is_only_in_the_first_half_is_not_enough(world: World) -> None:
    for i in range(MIN_TRADES):
        early = i < MIN_TRADES // 2
        jitter = 0.00005 * ((i % 5) - 2) / 2
        world.signal(
            (LATE, CONTROL),
            day=(i % 22) if early else 23 + i % 22,
            growth=(0.0002 if early else -0.00005) + jitter,
        )
    for i in range(MIN_TRADES):
        jitter = 0.00005 * ((i % 5) - 2) / 2
        world.signal((CONTROL,), day=i % DAYS, growth=-0.0002 + jitter)
    world.run_days()

    r = _result(world.judge())

    assert r.verdict == "not shown to help" and "both halves" in r.reason
    assert r.detail is not None and r.detail.mean > 0 and r.detail.halves[1] < 0


def test_trades_of_one_day_are_not_independent_the_daily_means_decide(world: World) -> None:
    # 150 trades on two days: the trade-level numbers look fine, two daily means cannot carry t 1.5
    for i in range(MIN_TRADES):
        day = i % 2
        jitter = 0.00005 * ((i % 5) - 2) / 2
        world.signal(
            (LATE, CONTROL), day=day, growth=(0.0003 if day == 0 else 0.00003) + jitter, slot=i // 2
        )
    for i in range(MIN_TRADES):
        jitter = 0.00005 * ((i % 5) - 2) / 2
        world.signal((CONTROL,), day=i % 2, growth=-0.0002 + jitter, slot=i // 2)
    world.run_days()

    r = _result(world.judge())

    assert r.verdict == "not shown to help" and "daily means" in r.reason
    assert r.detail is not None and r.detail.days_with_trades == 2
    assert r.detail.mean > 0 and r.detail.t >= 2.2 and r.detail.difference_t >= 1.0


# -------------------------------------------------------------------------- what counts


def test_a_signal_that_arrived_twice_counts_once(world: World) -> None:
    symbol = world.signal((LATE,), day=0, growth=0.0002)
    signal = StrategySignal(
        version=f"{LATE}-1",
        symbol=symbol,
        timeframe="15m",
        closed_bar_timestamp=BASE,
        direction=SignalDirection.LONG,
    )
    journal_signal(world.audit, LATE, signal, BASE + timedelta(minutes=16))  # the same bar again

    r = _result(world.judge())

    assert r.signals == 1 and r.trades == 1


def test_a_signal_younger_than_two_weeks_is_left_out(world: World) -> None:
    world.signal((LATE,), day=0, growth=0.0002, days_ago=13)
    world.signal((LATE,), day=0, growth=0.0002, days_ago=15)

    r = _result(world.judge())

    assert r.signals == 1


def test_a_symbol_has_one_open_trade_at_a_time(world: World) -> None:
    # the first is still open at the end of the data, so the next signal on the symbol cannot enter
    world.signal((LATE,), day=0, growth=0.0002, symbol="AAA")
    world.signal((LATE,), day=0, growth=0.0002, symbol="AAA", slot=1)

    r = _result(world.judge())

    assert r.signals == 2 and r.trades == 1


# The bars below are in the session (09:30 New York on the Monday of BASE): the shadow trades exit
# only there (2026-11-27), as the real bracket does.
SESSION_OPEN = weekday_open(BASE, 0)


def _frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    index = pd.date_range(SESSION_OPEN, periods=len(rows), freq="15min", tz="UTC", name="timestamp")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index).assign(
        volume=1000.0
    )


def test_play_out_skips_a_signal_while_the_symbols_trade_is_open_and_not_after_it(
    observe_store: Any, make_settings: Any
) -> None:
    flat = (100.0, 100.1, 99.9, 100.0)
    crash = (100.0, 100.0, 90.0, 91.0)  # through the stop
    observe_store.replace(
        "AAA",
        "15m",
        _frame([flat, flat, flat, flat, crash, flat, flat, flat]),
        adjustment="all",
        fetched_at=NOW,
    )

    def signal(index: int) -> SignalToPlay:  # a signal on bar `index` enters on bar index + 1
        return SignalToPlay(
            f"s{index}", "AAA", SESSION_OPEN + pd.Timedelta(minutes=15 * index), "x"
        )

    settings = make_settings()
    played = play_out(
        [signal(0), signal(1), signal(5)], observe_store, settings, one_at_a_time=True
    )

    # signal 0 enters on bar 1 and is stopped out on bar 4; signal 1 enters on bar 2 (busy: skipped);
    # signal 5 enters on bar 6, after the exit
    assert [t.signal_id for t in played.trades] == ["s0", "s5"]
    assert played.skipped_busy == 1 and played.trades[0].exit_reason == "STOP_LOSS"

    everything = play_out([signal(0), signal(1), signal(5)], observe_store, settings)
    assert [t.signal_id for t in everything.trades] == ["s0", "s1", "s5"]  # the Oracle judge's way


# ------------------------------------------------------------------------------ the looks


def test_two_looks_at_most_and_the_second_wants_double_and_a_higher_bar(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "MIN_TRADES", 10)
    monkeypatch.setattr(module, "MIN_RUN_DAYS", 5)
    bars: list[float] = []
    real_verdict = module._verdict

    def spy(detail: Any, bar: float) -> Any:
        bars.append(bar)
        return real_verdict(detail, bar)

    monkeypatch.setattr(module, "_verdict", spy)
    world.fill(trades=10, control_extra=10)
    world.run_days()

    first = _result(world.judge())
    assert first.detail is not None and first.looks_before == 0

    world.fill(trades=10, control_extra=10)  # 10 more of each: 20 in all
    second = _result(world.judge())
    assert second.detail is not None and second.looks_before == 1

    third = _result(world.judge())
    assert third.verdict == "no more looks" and third.detail is None
    assert bars == [2.2, 2.5]  # the first look's bar, then the higher one; no third look
    assert [look["look"] for look in world.looks()] == [1, 2]


def test_the_second_look_wants_twice_what_the_first_look_had(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    # at the real signal rate the first look has far more than the minimum; the second must not be
    # available at once on the same sample just because the minimum doubled is already there
    monkeypatch.setattr(module, "MIN_TRADES", 10)
    monkeypatch.setattr(module, "MIN_RUN_DAYS", 5)
    world.fill(trades=25, control_extra=25)
    world.run_days()
    assert _result(world.judge()).detail is not None  # the first look, with 25 trades

    with patch.object(module, "_detail", side_effect=AssertionError("computed a return")):
        again = _result(world.judge())  # 25 is more than twice the minimum, but not twice 25

    assert again.verdict == "no verdict" and "need 50" in again.reason

    world.fill(trades=25, control_extra=25)
    assert _result(world.judge()).detail is not None  # 50 trades: the second look
    assert [look["look"] for look in world.looks()] == [1, 2]


def test_between_the_looks_there_are_only_counts(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "MIN_TRADES", 10)
    monkeypatch.setattr(module, "MIN_RUN_DAYS", 5)
    world.fill(trades=10, control_extra=10)
    world.run_days()
    world.judge()  # the first look

    with patch.object(module, "_detail", side_effect=AssertionError("computed a return")):
        r = _result(world.judge())  # 10 trades, the second look wants 20

    assert r.verdict == "no verdict" and "need 20" in r.reason


# ------------------------------------------------------- the descriptive columns of a look


def _closed(i: int) -> datetime:
    """The signal bar of the i-th signal `World.fill` makes (its symbol is S{i + 1:04d})."""
    return BASE + timedelta(days=i % DAYS, minutes=15 * (i // DAYS))


def _context(world: World, symbol: str, closed: datetime, atr_pct: float, source: str) -> None:
    world.audit.record(
        SIGNAL_CONTEXT,
        {
            "symbol": symbol,
            "closed_bar": pd.Timestamp(closed).isoformat(),
            "source": source,
            "atr_pct": atr_pct,
        },
        when=closed + timedelta(minutes=2),
    )


class Daily:
    """A stand-in for the daily SIP bars: every calendar day closes at 100 and the next opens at 101,
    so each night is ln(1.01). S0001 has no daily bars at all. Fails on the call `fail_on` (1-based)."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on

    def __call__(self, symbols: Iterable[str], start: datetime) -> dict[str, pd.DataFrame]:
        self.calls.append(list(symbols))
        if self.fail_on == len(self.calls):
            raise ConnectionError("the daily bars could not be fetched")
        days = pd.date_range(start.date(), NOW.date(), freq="D")
        frame = pd.DataFrame({"open": 101.0, "close": 100.0}, index=days)
        return {s: frame for s in self.calls[-1] if s != "S0001"}


NIGHT_PCT = math.log(1.01) * 100


def test_a_look_shows_the_return_in_atr_units_by_the_signals_own_context_and_the_nights(
    world: World,
) -> None:
    world.fill()
    world.run_days()
    for i in range(60):  # a context for the first 60 of the candidate's 150 signals, ATR 2 %
        symbol = f"S{i + 1:04d}"
        _context(world, symbol, _closed(i), 2.0, f"candidate:{LATE}")
        # a later duplicate of the same bar and the context of another bar are not used
        _context(world, symbol, _closed(i), 50.0, "observer")
        _context(world, symbol, _closed(i) + timedelta(minutes=15), 50.0, "observer")
    played = play_out(
        [SignalToPlay(f"x{i}", f"S{i + 1:04d}", pd.Timestamp(_closed(i)), LATE) for i in range(60)],
        world.store,
        world.settings,
    ).trades
    expected = mean((float(t.exit_price) / float(t.entry_price) - 1) * 100 / 2.0 for t in played)

    j = judge_candidates(world.audit, world.store, world.settings, NOW, Daily())

    r = _result(j)
    assert r.verdict == "helps" and r.columns is not None
    own, control = r.columns
    assert (own.trades, own.atr_trades) == (MIN_TRADES, 60)
    assert own.mean_r_atr == pytest.approx(expected, rel=1e-9) and 1.0 < expected < 1.5
    # the control took the same 60 signals (and 150 of its own, without a context)
    assert (control.trades, control.atr_trades) == (2 * MIN_TRADES, 60)
    # every trade sleeps one night (entered after midnight, valued at the last bar the next morning)
    assert (own.leg_trades, own.slept) == (MIN_TRADES - 1, MIN_TRADES - 1)  # S0001: no daily bars
    assert own.mean_nights_pct == pytest.approx(NIGHT_PCT)
    text = format_candidates(j)
    assert f"return in ATR units: candidate {expected:+.3f} over 60 of {MIN_TRADES} trades" in text
    assert f"nights and days (log returns): candidate nights {NIGHT_PCT:+.3f} %" in text
    assert "descriptive, not criteria" in text and "control nights" in text
    assert text.index("descriptive") < text.index("This was a LOOK")


def test_below_the_minimum_no_daily_bar_is_fetched_and_no_column_is_shown(world: World) -> None:
    world.fill(trades=MIN_TRADES - 1)
    world.run_days()
    daily = Daily()

    j = judge_candidates(world.audit, world.store, world.settings, NOW, daily)

    assert daily.calls == [] and all(r.columns is None for r in j.results)
    assert "descriptive" not in format_candidates(j)


def test_a_look_whose_daily_bars_cannot_be_fetched_is_not_taken_and_can_be_taken_later(
    world: World,
) -> None:
    DIP = "dip_in_uptrend"
    for candidate in (LATE, DIP):
        world.fill(candidate)
    for day in range(DAYS):
        world.audit.record(
            CYCLE_EVENT, {"bar_start": "x", "errors": 0, DIP: 1}, when=BASE + timedelta(days=day)
        )

    # the first candidate's columns are fetched (calls 1 and 2), the second's fail (call 3): the
    # first candidate's look must not be journalled either
    with pytest.raises(ConnectionError):
        judge_candidates(world.audit, world.store, world.settings, NOW, Daily(fail_on=3))
    assert world.looks() == []

    j = judge_candidates(world.audit, world.store, world.settings, NOW, Daily())
    assert {d["candidate"] for d in world.looks()} == {LATE, DIP}
    assert _result(j, LATE).columns is not None and _result(j, DIP).columns is not None


def test_without_daily_bars_a_look_shows_the_atr_column_and_says_there_are_no_nights(
    world: World,
) -> None:
    world.fill()
    world.run_days()

    j = world.judge()  # no daily loader given

    r = _result(j)
    assert r.columns is not None and r.columns[0].leg_trades == 0
    text = format_candidates(j)
    assert f"candidate no daily bars for any of the {MIN_TRADES} trades" in text
    assert f"candidate no ATR on record (0 of {MIN_TRADES} trades)" in text


def test_a_look_shows_the_five_splits_of_the_candidates_trades_by_the_r_of_its_plan(
    world: World,
) -> None:
    world.fill()
    world.run_days()
    for i in range(60):  # the hour is known for 60 of the candidate's signals: 20 early, 40 later
        world.audit.record(
            SIGNAL_CONTEXT,
            {
                "symbol": f"S{i + 1:04d}",
                "closed_bar": pd.Timestamp(_closed(i)).isoformat(),
                "minutes_since_open": 0 if i < 20 else 45,
            },
            when=NOW,
        )
    for i in range(10):  # and for ten signals only the control has (S0151...): not the candidate's
        world.audit.record(
            SIGNAL_CONTEXT,
            {
                "symbol": f"S{MIN_TRADES + i + 1:04d}",
                "closed_bar": pd.Timestamp(_closed(i)).isoformat(),
                "minutes_since_open": 0,
            },
            when=NOW,
        )
    played = play_out(
        [SignalToPlay(f"x{i}", f"S{i + 1:04d}", pd.Timestamp(_closed(i)), LATE) for i in range(60)],
        world.store,
        world.settings,
    ).trades
    # the R of the plan, from the plan of the live settings: limit 0.1 % above the entry bar's open,
    # stop 4 % below the limit
    for t in played:
        plan = build_entry_plan(
            Decimal("100.0"),
            limit_buffer_pct=Decimal(str(world.settings.entry_limit_buffer_pct)),
            stop_loss_pct=Decimal(str(world.settings.stop_loss_pct)),
            take_profit_pct=Decimal(str(world.settings.take_profit_pct)),
        )
        assert (t.limit_price, t.stop_price) == (plan.limit_price, plan.stop_price)
    r = [float((t.exit_price - t.entry_price) / (t.limit_price - t.stop_price)) for t in played]  # type: ignore[operator]

    j = world.judge()

    s = _result(j).splits
    assert [x.name for x in s] == list(SPLITS)  # the registered five, in their order
    hour = s[3]
    assert (hour.n_true, hour.n_false) == (20, 40)
    assert hour.mean_true == pytest.approx(mean(r[:20])) and 0.4 < hour.mean_true < 0.7
    assert hour.mean_false == pytest.approx(mean(r[20:]))
    assert (s[0].n_true, s[0].n_false) == (0, 0)  # no group on record: on neither side
    text = format_candidates(j)
    assert "the five splits of section 16.3 over the candidate's trades" in text
    assert "hour: first 30 minutes: 20 / 40 trades, mean R +" in text
    assert "SHOWS SOMETHING" not in text and "not shown" not in text
    assert text.index("the five splits") < text.index("This was a LOOK")


def test_below_the_minimum_there_are_no_splits(world: World) -> None:
    world.fill(trades=MIN_TRADES - 1)
    world.run_days()

    j = world.judge()

    assert all(r.splits == () for r in j.results) and "five splits" not in format_candidates(j)


# ------------------------------------------------------------------------------ the command


def test_the_command_prints_the_counts(
    world: World, make_settings: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # the command reads the real clock, so the data hangs on it (a week to a month back)
    real_now = datetime.now(UTC)
    for i in range(5):
        world.signal(
            (LATE, CONTROL), day=0, growth=0.0002, closed_at=real_now - timedelta(days=20 + i)
        )
    world.run_days(3, start=real_now - timedelta(days=25))
    settings = make_settings(
        observe_database_url=f"sqlite:///{(tmp_path / 'observe.db').as_posix()}"
    )

    no_client = AssertionError("below the minimum no data client is made")
    with (
        patch("trading_system.cli.Settings", return_value=settings),
        patch("trading_system.data.alpaca_data.AlpacaData", side_effect=no_client),
    ):
        assert main(["judge-candidates"]) == 0

    out = capsys.readouterr().out
    assert "trading days run: 3 (need 40)" in out
    assert f"{LATE}: 5 mature signals, 5 trades; looks taken 0 of 2" in out
    assert "verdict: no verdict" in out and "Nothing is computed below the minimum" in out


def test_the_command_fetches_the_daily_sip_bars_for_a_look(
    world: World,
    make_settings: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "MIN_TRADES", 5)
    monkeypatch.setattr(module, "MIN_RUN_DAYS", 3)
    real_now = datetime.now(UTC)
    # The signals close at 15:00 UTC (10 or 11 in New York), not at the hour the test runs: a trade
    # lasts 30 hours, and one that entered after 18:00 in New York slept two nights, not the one the
    # numbers below are for (the test failed every day from 23:00 to 04:45 UTC).
    in_session = real_now.replace(hour=15, minute=0, second=0, microsecond=0)
    for i in range(5):
        world.signal(
            (LATE, CONTROL), day=0, growth=0.0002, closed_at=in_session - timedelta(days=20 + i)
        )
    world.run_days(3, start=real_now - timedelta(days=25))
    settings = make_settings(
        observe_database_url=f"sqlite:///{(tmp_path / 'observe.db').as_posix()}"
    )
    asked: list[tuple[Any, Any]] = []

    class Data:
        """Alpaca's data client: daily bars at midnight New York time, every night ln(1.01)."""

        def __init__(self, given: Any) -> None:
            assert given is settings

        def fetch_bars_bulk(
            self, symbols: Any, timeframe: Any, start: Any, end: Any, feed: Any = None
        ) -> Any:
            asked.append((timeframe, feed))
            index = pd.date_range(start.date(), end.date(), freq="D", tz="America/New_York")
            frame = pd.DataFrame({"open": 101.0, "close": 100.0}, index=index.tz_convert("UTC"))
            return {s: frame for s in symbols}

    with (
        patch("trading_system.cli.Settings", return_value=settings),
        patch("trading_system.data.alpaca_data.AlpacaData", Data),
    ):
        assert main(["judge-candidates"]) == 0

    out = capsys.readouterr().out
    assert f"{LATE}: 5 mature signals, 5 trades; looks taken 0 of 2" in out
    assert f"candidate nights {NIGHT_PCT:+.3f} %" in out and "over 5 of 5 trades" in out
    assert asked and all(feed == "sip" and str(tf) == str(TimeFrame.Day) for tf, feed in asked)
