"""Counts the signals that are lost because a stock's bar came late (2026-12-27).

A pass begins as soon as ONE symbol has the newest bar. A stock whose bar is not there yet is judged on
its bar before, which gives no fresh signal; by the next pass its late bar is no longer the last one, and
a cross on it is a signal nobody ever saw. Nothing is changed about that here: this only looks back at
every pass and says how often it happens, so that waiting for the bars can be decided on numbers.

A quiet stock on the IEX feed may have no trade in a quarter of an hour and so no bar at all. It counts
among the `late_symbols` of a pass, but never among the `late_signals`: those need the bar to arrive.
"""

import logging
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from trading_system.strategy.config import StrategyConfig
from trading_system.strategy.trend import generate_signals

logger = logging.getLogger(__name__)

LATE_SIGNAL_EVENT = "late_signal"
BAR = timedelta(minutes=15)
HOUR = timedelta(hours=1)
# A bar that has not come by then is one of a quarter without a trade.
FORGET_AFTER = timedelta(hours=1)


class LateBars:
    """Counts the signals lost because a bar came late."""

    def __init__(self, loop: str, config: StrategyConfig, audit_repo: Any = None) -> None:
        self.loop = loop  # who counts: two loops may share a journal
        self.config = config
        self.audit_repo = audit_repo
        self._missing: set[tuple[str, datetime]] = set()  # (symbol, start of the bar it lacked)

    def look(
        self,
        bars_15m: dict[str, pd.DataFrame],
        bars_1h: dict[str, pd.DataFrame],
        expected_bar_start: datetime,
        now: datetime,
    ) -> tuple[int, int]:
        """(symbols without the newest bar, signals on bars that came after their pass). Called once a
        pass, with the bars it works on. A count, never a condition: whatever breaks here is logged."""
        try:
            return self._look(bars_15m, bars_1h, expected_bar_start, now)
        except Exception as e:
            logger.warning(f"Could not count the late bars: {e}")
            return 0, 0

    def _look(
        self,
        bars_15m: dict[str, pd.DataFrame],
        bars_1h: dict[str, pd.DataFrame],
        expected: datetime,
        now: datetime,
    ) -> tuple[int, int]:
        """How many symbols lack the bar now, and how many signals were lost on earlier ones."""
        lost = 0
        for symbol, bar in sorted(self._missing):
            bars = bars_15m.get(symbol)
            if bars is not None and pd.Timestamp(bar) in bars.index:
                self._missing.discard((symbol, bar))
                if bar < expected:  # else the same bar is being tried again, and is not lost
                    lost += self._was_a_signal(symbol, bar, bars, bars_1h[symbol], now)
            elif now - bar > FORGET_AFTER:
                self._missing.discard((symbol, bar))
        late = [s for s, bars in bars_15m.items() if bars.index[-1] < pd.Timestamp(expected)]
        self._missing.update((symbol, expected) for symbol in late)
        if late:
            logger.info(
                f"{len(late)} of {len(bars_15m)} symbols have no bar of {expected:%H:%M} UTC (yet): "
                f"{', '.join(late[:10])}{', ...' if len(late) > 10 else ''}"
            )
        return len(late), lost

    def _was_a_signal(
        self, symbol: str, bar: datetime, bars: pd.DataFrame, hourly: pd.DataFrame, now: datetime
    ) -> bool:
        """What the strategy would have said about the symbol, had the bar been there in its time."""
        closed = pd.Timestamp(bar) + BAR
        signals = generate_signals(
            {symbol: bars[bars.index <= pd.Timestamp(bar)]},
            {symbol: hourly[hourly.index + HOUR <= closed]},
            self.config,
            closed.to_pydatetime(),
        )
        if not signals:
            return False
        logger.warning(f"Signal lost: the {bar:%H:%M} UTC bar of {symbol} came after its pass.")
        if self.audit_repo is not None:
            self.audit_repo.record(
                LATE_SIGNAL_EVENT,
                {"loop": self.loop, "symbol": symbol, "bar_start": bar.isoformat()},
                when=now,
            )
        return True
