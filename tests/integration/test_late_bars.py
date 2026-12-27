"""Signals on bars that came after their pass are counted, and nothing else changes (runtime/late_bars.py)."""

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pytest

from tests.fixtures.bars import make_bars
from tests.integration.test_fractional_cycle import _events
from trading_system.runtime.late_bars import LateBars
from trading_system.storage.repositories import AuditRepository
from trading_system.strategy.config import RUNTIME_STRATEGY

NOW = datetime(2026, 12, 23, 16, 0, 20, tzinfo=timezone.utc)
BAR = timedelta(minutes=15)
FIRST = datetime(2026, 12, 23, 15, 45, tzinfo=timezone.utc)  # the bar that closed at 16:00
Frames = tuple[pd.DataFrame, pd.DataFrame]


@pytest.fixture
def signal_bars() -> Frames:
    """Bars whose last one, FIRST, is a signal of the strategy."""
    bars_15m, bars_1h = make_bars(NOW)
    assert bars_15m.index[-1] == pd.Timestamp(FIRST)
    return bars_15m, bars_1h


def _next_bar(bars: pd.DataFrame) -> pd.DataFrame:
    """The same bars and one more, a quarter of an hour later."""
    more = bars.iloc[[-1]].copy()
    more.index = more.index + pd.Timedelta(minutes=15)
    return pd.concat([bars, more])


def _look(late: LateBars, frames: dict[str, Frames], bar: datetime) -> tuple[int, int]:
    return late.look(
        {s: f[0] for s, f in frames.items()},
        {s: f[1] for s, f in frames.items()},
        bar,
        bar + BAR + timedelta(seconds=20),
    )


@pytest.fixture
def late(session_factory: Any) -> LateBars:
    return LateBars("live", RUNTIME_STRATEGY, AuditRepository(session_factory))


def test_a_signal_on_a_bar_that_came_after_its_pass_is_counted_once(
    late: LateBars, signal_bars: Frames, session_factory: Any
) -> None:
    full, hourly = signal_bars
    in_time = (full, hourly)
    without_it = (full.iloc[:-1], hourly)

    assert _look(late, {"MSFT": in_time, "KO": without_it}, FIRST) == (1, 0)
    then = {"MSFT": (_next_bar(full), hourly), "KO": (_next_bar(full), hourly)}
    assert _look(late, then, FIRST + BAR) == (0, 1)  # KO's; MSFT's was seen in its time
    assert _look(late, then, FIRST + BAR) == (0, 0)

    (lost,) = _events(session_factory, "late_signal")
    assert lost == {"loop": "live", "symbol": "KO", "bar_start": FIRST.isoformat()}


def test_a_late_bar_without_a_cross_is_no_lost_signal(
    late: LateBars, signal_bars: Frames, session_factory: Any
) -> None:
    full, hourly = signal_bars
    calm = full.copy()
    calm.iloc[-1] = full.iloc[-2]  # the last bar repeats the one before: nothing crosses

    assert _look(late, {"KO": (calm.iloc[:-1], hourly)}, FIRST) == (1, 0)
    assert _look(late, {"KO": (_next_bar(calm), hourly)}, FIRST + BAR) == (0, 0)
    assert _events(session_factory, "late_signal") == []


def test_a_bar_that_comes_while_its_own_pass_is_tried_again_is_not_lost(
    late: LateBars, signal_bars: Frames
) -> None:
    full, hourly = signal_bars

    assert _look(late, {"KO": (full.iloc[:-1], hourly)}, FIRST) == (1, 0)
    assert _look(late, {"KO": (full, hourly)}, FIRST) == (0, 0)


def test_a_quarter_without_a_trade_is_forgotten(late: LateBars, signal_bars: Frames) -> None:
    full, hourly = signal_bars
    quiet = {"KO": (full.iloc[:-1], hourly)}

    for n in range(8):
        assert _look(late, quiet, FIRST + n * BAR) == (1, 0)

    assert len(late._missing) <= 5


def test_a_count_that_breaks_does_not_break_the_pass(
    late: LateBars, caplog: pytest.LogCaptureFixture
) -> None:
    assert late.look({"KO": None}, {}, FIRST, NOW) == (0, 0)  # type: ignore[dict-item]
    assert "Could not count the late bars" in caplog.text


def test_the_live_cycle_writes_the_counts_into_its_journal(
    run_cycle: Any, session_factory: Any
) -> None:
    def one_was_late(cycle: Any) -> None:
        cycle.late_bars.look = lambda *args: (3, 2)

    done = run_cycle(tweak=one_was_late)

    assert done.report.submitted == 1  # the counts change nothing
    (entry,) = _events(session_factory, "entries_cycle")
    assert (entry["late_symbols"], entry["late_signals"]) == (3, 2)


def test_a_pass_with_every_bar_in_time_counts_nothing(run_cycle: Any, session_factory: Any) -> None:
    run_cycle()

    (entry,) = _events(session_factory, "entries_cycle")
    assert (entry["late_symbols"], entry["late_signals"]) == (0, 0)
