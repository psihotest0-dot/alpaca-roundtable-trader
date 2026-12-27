"""The live loop's bars from its own candle store, not a whole download every pass (2026-12-17).

**Why.** Each pass used to download the whole window again: 30 days of 15-minute and 30 days of
hourly bars of every symbol, in two requests. On 2026-12-17 that took 20 to 48 s a pass for the 55
stocks (`Market data fetched` in the log), while the same two requests took 13 s at a quiet minute:
the time went on the observer, `trader` and `paper3` asking at the same moment after every bar.
`paper3` sends its order only after this step, so the wait was paid in the entry price.

**How.** The way the observer has read its bars since 2026-11-06 (runtime/observe.py): at the start
of a pass the store (table `market_bars` of the loop's own database) is brought up to date with the
same `update_history` as `fetch-history`, which downloads again only the last `OVERLAP` (7 days) of
what is stored and adds it, and downloads a symbol's whole window again when the oldest shared bars
disagree about price (a dividend or a split re-adjusts Alpaca's past). Then the window is read back
and goes through the same `AlpacaData.assemble` as a download, so the strategy gets the same frames.
A failed update is a failed pass (retried, as a failed download was): stale bars are never traded on.

**What differs from a download.** A correction Alpaca makes to a bar older than the overlap, without
a price change in the oldest shared bars, is not seen. Bars older than the window stay stored (the
backtest reads them in `trading.db`, where the `data` service keeps 180 days of the watchlist) until
they are LIVE_BARS_KEEP_DAYS old; 0 keeps them for good.
`LIVE_BARS_FROM_STORE=false` brings back the download of the whole window, with no new image.
"""

import logging
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any, Optional, Sequence

import pandas as pd

from trading_system.data.alpaca_data import AlpacaData
from trading_system.data.history import update_history
from trading_system.storage.repositories import MarketBarRepository

logger = logging.getLogger(__name__)


class StoredBars:
    """`load_universe` of AlpacaData, through the candle store. The live price and everything
    else still come from AlpacaData itself."""

    def __init__(
        self,
        data: AlpacaData,
        store: MarketBarRepository,
        updater: Callable[..., Any] = update_history,
        keep_days: int = 0,
    ) -> None:
        self.data = data
        self.store = store
        self._updater = updater
        self._keep_days = keep_days  # 0: nothing is deleted
        self._pruned_on: Optional[date] = None

    def load_universe(
        self,
        symbols: Sequence[str],
        now: datetime,
        lookback_days: int,
        htf_lookback_days: int,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        """The bars `AlpacaData.load_universe` would give, after the store is brought up to date.
        Raises when the update fails: the caller skips the pass and tries again."""
        windows = {"15m": lookback_days, "1h": htf_lookback_days}
        started = time.perf_counter()
        downloaded: dict[str, int] = {}
        for timeframe, days in windows.items():
            report = self._updater(
                self.data,
                self.store,
                list(symbols),
                [timeframe],
                start=now - timedelta(days=days),
                now=now,
            )
            downloaded[timeframe] = getattr(report, "rows_written", 0)
        updated = time.perf_counter()
        stored = {
            timeframe: self.store.load(symbols, timeframe, start=now - timedelta(days=days))
            for timeframe, days in windows.items()
        }
        # The same line as a download, so the times can be read next to the old ones.
        logger.info(
            "Market data fetched: 15m %d rows, 1h %d rows from the store, updated in %.1f s "
            "(%d + %d rows downloaded again) and read in %.1f s (%d symbols).",
            sum(len(df) for df in stored["15m"].values()),
            sum(len(df) for df in stored["1h"].values()),
            updated - started,
            downloaded["15m"],
            downloaded["1h"],
            time.perf_counter() - updated,
            len(symbols),
        )
        self._prune(now)
        return self.data.assemble(symbols, stored["15m"], stored["1h"], now)

    def _prune(self, now: datetime) -> None:
        """Once a day, the bars older than `keep_days` go. A failure costs nothing but room: it is
        logged and tried again the next day, and the pass goes on."""
        if self._keep_days <= 0 or self._pruned_on == now.date():
            return
        self._pruned_on = now.date()
        try:
            gone = self.store.delete_before(now - timedelta(days=self._keep_days))
        except Exception as exc:
            logger.warning("The old bars were not deleted: %s", type(exc).__name__)
            return
        if gone:
            logger.info("%d stored bars older than %d days deleted.", gone, self._keep_days)
