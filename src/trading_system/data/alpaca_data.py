import logging
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional, Sequence

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from pydantic import SecretStr

from trading_system.common.retry import retry_read_request
from trading_system.config import Settings
from trading_system.data.bars import normalize_bars
from trading_system.data.live_price import LivePrice

logger = logging.getLogger(__name__)

# alpaca-py 0.36 to 0.44 has no TimeFrame.__mul__, so `TimeFrame.Minute * 15` raises
# TypeError. Build the 15-minute frame explicitly.
FIFTEEN_MINUTES = TimeFrame(15, TimeFrameUnit.Minute)
ONE_HOUR = TimeFrame(1, TimeFrameUnit.Hour)

_OHLCV = ("open", "high", "low", "close", "volume")

# Alpaca's free plan serves the full-market (SIP) history only when the request ends at least 15
# minutes in the past; a request that reaches closer to now is refused. One minute of margin.
SIP_DELAY = timedelta(minutes=16)


def _aware(moment: datetime) -> datetime:
    """`moment` as a UTC time; a naive one is taken to be UTC already."""
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


class AlpacaData:
    """
    Market Data Adapter using Alpaca's StockHistoricalDataClient.

    If configured to use 'iex' feed, note that IEX data limitations apply (less volume,
    potentially missing trades that occurred on other exchanges). Use 'sip' for full market data.

    Every frame it returns is in the canonical shape of data.bars.normalize_bars.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        api_key = (
            settings.alpaca_api_key.get_secret_value()
            if isinstance(settings.alpaca_api_key, SecretStr)
            else settings.alpaca_api_key
        )
        secret_key = (
            settings.alpaca_secret_key.get_secret_value()
            if isinstance(settings.alpaca_secret_key, SecretStr)
            else settings.alpaca_secret_key
        )

        self.client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
        self.feed = settings.data_feed.lower()  # 'iex' or 'sip'

    @retry_read_request()
    def fetch_bars_bulk(
        self,
        symbols: Sequence[str],
        timeframe: TimeFrame,
        start: datetime,
        end: datetime,
        feed: Optional[str] = None,
    ) -> dict[str, pd.DataFrame]:
        """Bars for all `symbols` in ONE request (alpaca-py pages through the results).

        Symbols without any bars are left out of the result. Prices are adjusted for
        splits and dividends so that a split inside the lookback window cannot look like
        a crash to the indicators.

        `feed` overrides the configured one for this request. On "sip" the end is held back
        by SIP_DELAY (the free plan refuses anything closer to now)."""
        if not symbols:
            return {}

        used = (feed or self.feed).lower()
        if used == "sip":
            end = min(_aware(end), datetime.now(timezone.utc) - SIP_DELAY)

        request = StockBarsRequest(
            symbol_or_symbols=list(symbols),
            timeframe=timeframe,
            start=start,
            end=end,
            feed=DataFeed(used),
            adjustment=Adjustment.ALL,
        )
        # get_stock_bars returns a BarSet (or a raw dict only if raw_data=True, which we never set).
        frame = getattr(self.client.get_stock_bars(request), "df", None)
        if frame is None or frame.empty:
            return {}

        if not isinstance(frame.index, pd.MultiIndex):
            # Not what alpaca-py returns for a symbol list, but harmless to accept for one symbol.
            frame = pd.concat({symbols[0]: frame}, names=["symbol"])

        result: dict[str, pd.DataFrame] = {}
        for symbol, bars in frame.groupby(level="symbol"):
            missing = [c for c in _OHLCV if c not in bars.columns]
            if missing:
                raise ValueError(f"bars for {symbol} lack columns {missing}")
            result[str(symbol)] = normalize_bars(bars)
        return result

    @retry_read_request()
    def fetch_latest_prices(self, symbols: Sequence[str]) -> dict[str, LivePrice]:
        """The last trade of every symbol in ONE request. Symbols that have not traded are
        left out. The caller decides whether a price is fresh enough (data.live_price)."""
        if not symbols:
            return {}

        request = StockLatestTradeRequest(symbol_or_symbols=list(symbols), feed=DataFeed(self.feed))
        # get_stock_latest_trade returns {symbol: Trade} (a raw dict only if raw_data=True).
        trades = self.client.get_stock_latest_trade(request)
        return {
            str(symbol): LivePrice(price=Decimal(str(trade.price)), timestamp=trade.timestamp)
            for symbol, trade in trades.items()
        }

    def load_universe(
        self,
        symbols: Sequence[str],
        now: datetime,
        lookback_days: int,
        htf_lookback_days: int,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        """15-minute and 1-hour bars for every symbol, cleaned, cut to closed bars and
        aligned, ready for strategy.trend.generate_signals. Two requests in total.

        Symbols that lack bars on either timeframe are skipped (logged, not fatal)."""
        started = time.perf_counter()
        bars_15m = self.fetch_bars_bulk(
            symbols, FIFTEEN_MINUTES, now - timedelta(days=lookback_days), now
        )
        between = time.perf_counter()
        bars_1h = self.fetch_bars_bulk(
            symbols, ONE_HOUR, now - timedelta(days=htf_lookback_days), now
        )
        # Where the time of a pass goes (2026-11-10: a pass spent 44 to 123 s here in market hours and
        # 21 s at night, 78 % of it on the hourly request): one line per pass, so it can be read later.
        logger.info(
            "Market data fetched: 15m %d rows in %.1f s, 1h %d rows in %.1f s (%d symbols).",
            sum(len(df) for df in bars_15m.values()),
            between - started,
            sum(len(df) for df in bars_1h.values()),
            time.perf_counter() - between,
            len(symbols),
        )
        return self.assemble(symbols, bars_15m, bars_1h, now)

    def assemble(
        self,
        symbols: Sequence[str],
        bars_15m: dict[str, pd.DataFrame],
        bars_1h: dict[str, pd.DataFrame],
        now: datetime,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        """The raw bars of both timeframes made into what the strategy reads: cleaned, cut to
        the bars closed at `now` and aligned. Shared by the download (`load_universe`) and the
        candle store (data/live_bars.py), so both paths hand the strategy the same frames.

        Symbols that lack bars on either timeframe are skipped (logged, not fatal)."""
        out_15m: dict[str, pd.DataFrame] = {}
        out_1h: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            df_15m, df_1h = bars_15m.get(symbol), bars_1h.get(symbol)
            if df_15m is None or df_1h is None:
                logger.warning(
                    "No bars returned for %s (15m: %s, 1h: %s)",
                    symbol,
                    df_15m is not None,
                    df_1h is not None,
                )
                continue
            df_15m, df_1h = self.align_and_filter(
                self.clean_and_deduplicate(df_15m), self.clean_and_deduplicate(df_1h), now
            )
            if not df_15m.empty and not df_1h.empty:
                out_15m[symbol] = df_15m
                out_1h[symbol] = df_1h
        return out_15m, out_1h

    def clean_and_deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensures UTC timestamps, sorts, and removes duplicates.
        """
        if df.empty:
            return df

        # Ensure UTC
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        elif str(df.index.tz) != "UTC":
            df.index = df.index.tz_convert("UTC")

        # Deduplicate and sort
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        return df

    def align_and_filter(
        self, df_15m: pd.DataFrame, df_1h: pd.DataFrame, current_time: datetime
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Applies business logic:
        1. Keep only closed bars (if timestamp is the start of the bar,
           we assume bar is closed if current_time >= timestamp + timeframe).
        2. Align 15m and 1h without lookahead.
        3. Drop incomplete hourly bars.
        4. Detect missing/stale data (do not forward fill).
        """
        # Ensure UTC
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=timezone.utc)

        # 1. Filter out unclosed bars
        # Alpaca timestamps are start of bar.
        # A 15m bar starting at 09:30 is closed at 09:45.
        if not df_15m.empty:
            df_15m = df_15m[df_15m.index + pd.Timedelta(minutes=15) <= current_time]
        if not df_1h.empty:
            df_1h = df_1h[df_1h.index + pd.Timedelta(hours=1) <= current_time]

        # If either is empty after filtering, return empty
        if df_15m.empty or df_1h.empty:
            return pd.DataFrame(), pd.DataFrame()

        # 2. Alignment
        # For a 15m bar at T the strategy needs an hourly bar closed by the time T closes (an hourly
        # bar at t_1h closes at t_1h + 1h; a 15m bar at t_15m at t_15m + 15m). A 15m bar is kept
        # when at least one hourly bar closed by then, i.e. when it closes no earlier than the
        # first hourly bar does. (Until 2026-12-17 a loop over every 15m bar asked the same
        # question of the whole hourly frame: the same answer, seconds per pass for 55 symbols.)
        first_hourly_close = df_1h.index.min() + pd.Timedelta(hours=1)
        df_15m_aligned = df_15m[df_15m.index + pd.Timedelta(minutes=15) >= first_hourly_close]

        # Detect missing data (e.g. gaps in 15m or 1h). We do NOT forward fill.
        # We just return the sparse data, the strategy must handle it.

        return df_15m_aligned, df_1h
