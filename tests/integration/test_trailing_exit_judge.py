"""Variant 24, the trailing stop without a target (docs/strategy-research-plan.md, section 18): the
play-out (backtest/shadow.py: simulate_trailing_trade) on bars with a known truth, and its judge
(research/trailing_candidate.py) on the made-up world of the ATR exit's tests."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.fixtures.sessions import session_bar
from tests.integration.test_atr_exit_judge import (
    BASE,
    GOOD,
    NOW,
    REVERSAL,
    Daily,
    World,
    _from_closes,
)
from trading_system.backtest.shadow import SignalToPlay, play_out, simulate_trailing_trade
from trading_system.research import atr_candidate
from trading_system.research import candidates as candidates_module
from trading_system.research.atr_candidate import ATR_CANDIDATE
from trading_system.research.candidates import JUDGEMENT_EVENT, MIN_TRADES
from trading_system.research.trailing_candidate import (
    FIRST_LOOK_T,
    SECOND_LOOK_T,
    TRAIL_PCT,
    TRAILING_CANDIDATE,
    format_trailing_exit,
    judge_trailing_exit,
)
from trading_system.storage.research import open_observe_store

UTC = timezone.utc
Row = tuple[float, float, float, float]  # open, high, low, close


def _trade(rows: list[Row], *, stop: str = "96", peak: str = "100", starts: Any = None) -> Any:
    """A trailing trade entered at 100 on the first of `rows` (session bars from a Monday open
    unless `starts` gives the index), no costs."""
    index = (
        starts
        if starts is not None
        else pd.date_range(session_bar(BASE, 0, 0), periods=len(rows), freq="15min")
    )
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)
    return simulate_trailing_trade(
        symbol="AAA",
        signal_id="s",
        verdict="x",
        bars=frame,
        entry_time=index[0].to_pydatetime(),
        entry_price=Decimal("100"),
        stop_loss=Decimal(stop),
        peak=Decimal(peak),
        trail_pct=TRAIL_PCT,
        slippage_pct=0.0,
        fee_pct=0.0,
    )


# ------------------------------------------------------------------- what was registered


def test_the_numbers_in_the_code_are_the_ones_registered_before_any_code() -> None:
    assert TRAIL_PCT == Decimal("0.04")
    assert (FIRST_LOOK_T, SECOND_LOOK_T) == (2.75, 3.0)
    assert TRAILING_CANDIDATE == "trend_cross_trailing_4"


# ------------------------------------------------------------------------ the trailing stop


def test_the_stop_follows_the_highest_high_and_never_falls() -> None:
    # up to a high of 110, a pull-back to 107 (the stop is 105.6 by then), up again, then down
    trade = _trade(
        [
            (100, 101, 99.5, 100.5),
            (100.5, 110, 100.4, 109),
            (109, 109, 107, 107.5),  # above 105.6: the stop holds, and does not fall to 102.6
            (107.5, 107.6, 105, 105.2),  # through 105.6
        ]
    )
    assert trade.exit_reason == "STOP_LOSS"
    assert float(trade.exit_price) == pytest.approx(105.6)
    assert trade.pnl_pct == pytest.approx(0.056)
    assert trade.stop_price == Decimal("96")  # the STARTING stop: the planned risk


def test_within_a_bar_the_low_is_checked_before_the_high_raises_the_stop() -> None:
    # The second bar goes to 110 and down to 104: had its high raised the stop (to 105.6) first, it
    # would have closed at 105.6. Pessimistic: the low meets the stop as it stood (96 under a peak of
    # 100, then 96), so nothing closes in that bar, and the next bar opens at 104.5, under 105.6.
    trade = _trade(
        [
            (100, 100.2, 99.9, 100),
            (100, 110, 104, 104.2),
            (104.5, 104.6, 104.1, 104.3),
        ]
    )
    assert trade.exit_reason == "STOP_LOSS"
    assert float(trade.exit_price) == pytest.approx(104.5)  # the gap fills at the open
    assert trade.exit_time == pd.Timestamp(session_bar(BASE, 0, 2)).to_pydatetime()


def test_the_entry_bar_itself_can_be_stopped_at_the_starting_stop() -> None:
    trade = _trade([(100, 100.5, 95, 95.5), (95.5, 96, 95, 95.2)])
    assert trade.exit_reason == "STOP_LOSS" and float(trade.exit_price) == pytest.approx(96)
    assert trade.exit_time == pd.Timestamp(session_bar(BASE, 0, 0)).to_pydatetime()


def test_there_is_no_target_a_steady_rise_stays_open_at_the_last_close() -> None:
    rows: list[Row] = [(100 + k, 101 + k, 99.9 + k, 101 + k) for k in range(30)]
    trade = _trade(rows)
    assert trade.exit_reason == "OPEN"
    assert float(trade.exit_price) == pytest.approx(130)


def test_bars_outside_the_regular_session_neither_close_nor_raise_the_stop() -> None:
    first = pd.Timestamp(session_bar(BASE, 0, 0))
    after_close = first + pd.Timedelta(hours=7)  # 16:30 New York
    next_open = pd.Timestamp(session_bar(BASE, 1, 0))
    index = pd.DatetimeIndex([first, after_close, next_open])
    trade = _trade(
        [
            (100, 100.5, 99.5, 100),
            (100, 150, 90, 100),  # after the close: no exit at 96, no peak of 150
            (100, 100.2, 97, 97.5),  # under a stop of 144 had the 150 counted; over 96
        ],
        starts=index,
    )
    assert trade.exit_reason == "OPEN" and float(trade.exit_price) == pytest.approx(97.5)


def test_the_starting_peak_is_the_limit() -> None:
    # A limit of 102 with the plan's stop at 97.92: a high of 101 keeps the stop at 97.92
    # (101 * 0.96 = 96.96 is lower), so a low of 97.5 closes the trade there.
    trade = _trade([(100, 101, 99, 100), (100, 100.5, 97.5, 98)], stop="97.92", peak="102")
    assert trade.exit_reason == "STOP_LOSS" and float(trade.exit_price) == pytest.approx(97.92)


def test_the_play_out_takes_one_candidate_exit_at_a_time(
    world_t: World, make_settings: Any
) -> None:
    sig = SignalToPlay("s", "AAA", session_bar(BASE, 0, 0), "x")
    with pytest.raises(ValueError, match="give one"):
        play_out([sig], world_t.store, world_t.settings, exit_rule=object(), trail_pct=TRAIL_PCT)  # type: ignore[arg-type]


def test_the_play_out_starts_from_the_live_plan_and_rides_past_the_target(
    world_t: World,
) -> None:
    # +6 %: past the live 5 % target, and the trailing stop has no target
    world_t.signal(_from_closes([6.0, 6.1, 6.2]), day=0, rng=1.0, symbol="AAA")
    sig = SignalToPlay("s", "AAA", session_bar(BASE, 0, 0), "x")

    live = play_out([sig], world_t.store, world_t.settings)
    candidate = play_out([sig], world_t.store, world_t.settings, trail_pct=TRAIL_PCT)

    assert live.trades[0].exit_reason == "TAKE_PROFIT"
    assert candidate.trades[0].exit_reason == "OPEN"
    # the same plan: the same fill and the same starting stop (the risk R is measured on)
    assert candidate.trades[0].entry_price == live.trades[0].entry_price
    assert candidate.trades[0].stop_price == live.trades[0].stop_price
    assert candidate.trades[0].limit_price == live.trades[0].limit_price


# ------------------------------------------------------------------------------- the judge


def _run_on(peak_bars: int) -> list[tuple[float, float]]:
    """+0.6 % a bar for `peak_bars` bars (to well past the live 5 % target), then down 1.2 % a bar."""
    top = 0.6 * peak_bars
    return _from_closes(
        [0.6 * k for k in range(1, peak_bars + 1)] + [top - 1.2 * j for j in range(1, 20)]
    )


RUNS = [_run_on(n) for n in (17, 18, 19, 20, 21)]  # peaks of +10.2 % to +12.6 %


class TrailingWorld(World):
    def runs(self, count: int, *, first_day: int = 0, days: int = 15) -> None:
        """Rises that run on past the live target and turn: each a different peak, so the trailing
        stop's trades differ from one another (a t needs a spread)."""
        for i in range(count):
            self.signal(RUNS[i % 5], day=first_day + i % days, slot=i // days)

    def judge(self) -> Any:
        return judge_trailing_exit(self.audit, self.store, self.settings, NOW)

    def looks(self, name: str = TRAILING_CANDIDATE) -> list[dict[str, Any]]:
        return [
            d
            for _, d in self.audit.events(
                JUDGEMENT_EVENT, datetime(2000, 1, 1, tzinfo=UTC), NOW + timedelta(days=1)
            )
            if d.get("candidate") == name
        ]


@pytest.fixture
def world_t(session_factory: Any, tmp_path: Path, db_url: str, make_settings: Any) -> TrailingWorld:
    store = open_observe_store(f"sqlite:///{(tmp_path / 'observe.db').as_posix()}", db_url)
    return TrailingWorld(session_factory, store, make_settings())


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    """The logic of the looks on a dozen trades (the rules live in research/atr_candidate.py)."""
    monkeypatch.setattr(atr_candidate, "MIN_TRADES", 12)
    monkeypatch.setattr(atr_candidate, "MIN_RUN_DAYS", 5)
    monkeypatch.setattr(candidates_module, "MIN_TRADES", 12)


def test_below_the_minimum_only_counts_are_shown_and_nothing_is_journalled(
    world_t: TrailingWorld,
) -> None:
    world_t.fill(GOOD, MIN_TRADES - 1)
    world_t.run_days()

    j = world_t.judge()

    assert (j.pairs, j.verdict, j.detail) == (MIN_TRADES - 1, "no verdict", None)
    assert "Nothing is computed below the minimum" in j.reason and world_t.looks() == []
    text = format_trailing_exit(j)
    assert "trend_cross_trailing_4: the live stop trailing 4 % under the highest high" in text
    assert "without an ATR" not in text


def test_a_rise_that_runs_on_helps_and_the_look_is_journalled_under_its_own_name(
    world_t: TrailingWorld, small: None
) -> None:
    # The live exit takes +5 %; the trailing stop rides on and leaves about 4 % under peaks of +10 %
    # to +13 %, so about +6 % to +8 %.
    world_t.runs(15)
    world_t.run_days()

    j = judge_trailing_exit(world_t.audit, world_t.store, world_t.settings, NOW, Daily())

    assert j.verdict == "helps" and j.detail is not None
    assert j.detail.mean > j.detail.fixed_mean > 0 and j.detail.difference > 0
    assert [look["look"] for look in world_t.looks()] == [1]
    assert world_t.looks(ATR_CANDIDATE) == []  # the ATR exit's looks are its own
    assert j.columns is not None and "This was a LOOK" in format_trailing_exit(j)


def test_a_reversal_after_the_target_does_not_help(world_t: TrailingWorld, small: None) -> None:
    # REVERSAL: up to +5.4 % and then down 1.2 % a bar. The live exit has its +5 %; the trailing
    # stop leaves on the way down, under +5 % after the slippage and the pessimistic bar.
    world_t.fill(REVERSAL, 15, days=15)
    world_t.run_days()

    j = world_t.judge()

    assert j.verdict == "not shown to help" and j.detail is not None
    assert j.detail.difference < 0 and "difference to the live exit" in j.reason


def test_the_bar_is_the_registered_one_for_both_looks(
    world_t: TrailingWorld, small: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    bars: list[float] = []
    real = atr_candidate._verdict

    def spy(detail: Any, bar: float) -> Any:
        bars.append(bar)
        return real(detail, bar)

    monkeypatch.setattr(atr_candidate, "_verdict", spy)
    world_t.runs(15)
    world_t.run_days()
    assert world_t.judge().detail is not None
    world_t.runs(15, first_day=15)
    assert world_t.judge().detail is not None
    assert world_t.judge().verdict == "no more looks"
    assert bars == [2.75, 3.0]
