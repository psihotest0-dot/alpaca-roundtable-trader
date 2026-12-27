"""Commands that bring the stores up to date from Alpaca."""

import argparse
from collections.abc import Callable

from pydantic import ValidationError

from trading_system.config import Settings


def fetch_history(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`fetch-history`: brings the 15-minute and 1-hour bars of the watchlist up to date."""
    try:
        from datetime import datetime, timedelta, timezone

        from trading_system.data.alpaca_data import AlpacaData
        from trading_system.data.history import TIMEFRAMES, update_history
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import MarketBarRepository

        settings = load_settings()
        symbols = (
            [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            if args.symbols
            else settings.watchlist_symbols
        )
        now = datetime.now(timezone.utc)
        repo = MarketBarRepository(get_session_factory(get_engine(settings.database_url)))
        print(f"Updating {len(symbols)} symbols, {args.days} days back...")
        report = update_history(
            AlpacaData(settings),
            repo,
            symbols,
            list(TIMEFRAMES),
            start=now - timedelta(days=args.days),
            now=now,
        )
        for name in TIMEFRAMES:
            written = sum(n for (_, tf), n in report.rows.items() if tf == name)
            again = [s for s, tf in report.downloaded_again if tf == name]
            line = f"{name}: {written:,} rows written"
            if again:
                line += f"; prices out of date, downloaded again: {', '.join(again)}"
            print(line)
        if report.no_data:
            print("No data from Alpaca for: " + ", ".join(sorted({s for s, _ in report.no_data})))
        return 0
    except ValidationError as e:
        print(f"Configuration validation failed:\n{e}")
        return 1
    except Exception as e:
        print(f"fetch-history error: {e}")
        return 1


def fetch_observe(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`fetch-observe`: the same for the observation universe and the Oracle's extra stocks, into
    observe.db."""
    try:
        from datetime import datetime, timedelta, timezone

        from trading_system.data.alpaca_data import AlpacaData
        from trading_system.data.history import TIMEFRAMES, update_history
        from trading_system.data.universe import observation_universe, oracle_extra_symbols
        from trading_system.runtime.observe import EXTRA_HISTORY_DAYS
        from trading_system.storage.research import SameDatabaseError, open_observe_store

        settings = load_settings()
        symbols = observation_universe(settings.watchlist_symbols)
        extra = oracle_extra_symbols(settings.watchlist_symbols)
        try:
            repo = open_observe_store(settings.observe_database_url, settings.database_url)
        except SameDatabaseError as e:
            print(f"fetch-observe error: {e}")
            return 1
        now = datetime.now(timezone.utc)
        print(f"Updating {len(symbols)} symbols, {args.days} days back...")
        data = AlpacaData(settings)
        report = update_history(
            data,
            repo,
            symbols,
            list(TIMEFRAMES),
            start=now - timedelta(days=args.days),
            now=now,
        )
        if extra:
            # The Oracle observer's extra stocks keep a shorter history of their own
            # (docs/oracle-provider-task.md, section 5.2).
            extra_days = min(args.days, EXTRA_HISTORY_DAYS)
            print(f"Updating {len(extra)} extra symbols, {extra_days} days back...")
            more = update_history(
                data,
                repo,
                extra,
                list(TIMEFRAMES),
                start=now - timedelta(days=extra_days),
                now=now,
            )
            report.rows.update(more.rows)
            report.downloaded_again.extend(more.downloaded_again)
            report.no_data.extend(more.no_data)
        for name in TIMEFRAMES:
            written = sum(n for (_, tf), n in report.rows.items() if tf == name)
            print(f"{name}: {written:,} rows written")
        if report.no_data:
            print("No data from Alpaca for: " + ", ".join(sorted({s for s, _ in report.no_data})))
        return 0
    except Exception as e:
        print(f"fetch-observe error: {e}")
        return 1


def fetch_daily(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`fetch-daily`: the daily bars of the research universe, into research.db."""
    try:
        from datetime import datetime, timedelta, timezone

        from trading_system.data.alpaca_data import AlpacaData
        from trading_system.data.history import (
            RESEARCH_TIMEFRAMES,
            stale_symbols,
            update_history,
        )
        from trading_system.data.universe import MARKET_SYMBOL, research_universe
        from trading_system.storage.research import SameDatabaseError, open_research_store

        settings = load_settings()
        symbols = (
            [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            if args.symbols
            else research_universe()
        )
        since = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        try:
            repo = open_research_store(settings.research_database_url, settings.database_url)
        except SameDatabaseError as e:
            print(f"fetch-daily error: {e}")
            return 1
        print(f"Updating {len(symbols)} symbols, daily bars from {args.since}...")
        report = update_history(
            AlpacaData(settings),
            repo,
            symbols,
            list(RESEARCH_TIMEFRAMES),
            start=since,
            now=datetime.now(timezone.utc),
        )
        print(f"1d: {report.rows_written:,} rows written")
        if report.downloaded_again:
            again = sorted({s for s, _ in report.downloaded_again})
            print(
                "Downloaded again from the start (prices re-adjusted, or the history is "
                "shorter than asked for): " + ", ".join(again)
            )
        if report.no_data:
            print("No data from Alpaca for: " + ", ".join(sorted({s for s, _ in report.no_data})))
        stale = [
            (s, last)
            for s, last in stale_symbols(repo, symbols, "1d", tolerance=timedelta(days=5))
            if (s, "1d") not in report.no_data
        ]
        if stale:
            print(
                "WARNING, the newest bar is old (renamed, delisted or halted?): "
                + ", ".join(f"{s} ({last:%Y-%m-%d})" for s, last in stale if last is not None)
            )
        market = repo.span(MARKET_SYMBOL, "1d")
        if market is not None:
            print(f"{MARKET_SYMBOL}: {market[0]:%Y-%m-%d} to {market[1]:%Y-%m-%d}")
        return 0
    except Exception as e:
        print(f"fetch-daily error: {e}")
        return 1


def fetch_news(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`fetch-news`: brings the news cache up to date, or fills it `--days` back."""
    try:
        from datetime import datetime, timezone

        from trading_system.data.news import NewsFeed, update_news
        from trading_system.data.universe import news_symbols as all_news_symbols
        from trading_system.storage.news import SameNewsDatabaseError, open_news_store

        settings = load_settings()
        news_symbols = (
            [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            if args.symbols
            else all_news_symbols(settings.watchlist_symbols)
        )
        try:
            store = open_news_store(
                settings.news_database_url,
                settings.database_url,
                settings.research_database_url,
            )
        except SameNewsDatabaseError as e:
            print(f"fetch-news error: {e}")
            return 1
        now = datetime.now(timezone.utc)
        news_report = update_news(NewsFeed(settings), store, news_symbols, now=now, days=args.days)
        newest = store.latest_created_at()
        print(
            f"News for {len(news_symbols)} symbols: {news_report.new} new, "
            f"{news_report.updated} changed, {news_report.unchanged} already stored "
            f"({news_report.windows} request window(s)); {store.count():,} articles in the "
            f"cache, newest published {newest:%Y-%m-%d %H:%M} UTC"
            if newest
            else "No news came back."
        )
        if news_report.full_windows:
            print(
                "WARNING, a window reached the limit, some articles may be missing: "
                + ", ".join(f"{w:%Y-%m-%d %H:%M}" for w in news_report.full_windows)
            )
        return 0
    except Exception as e:
        print(f"fetch-news error: {e}")
        return 1


def fetch_crypto_daily(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`fetch-crypto-daily`: the daily bars of the crypto pairs, into crypto.db."""
    try:
        from datetime import datetime, timezone

        from trading_system.data.crypto import (
            CRYPTO_UNIVERSE,
            MARKET_COIN,
            CryptoDailyFeed,
            update_crypto_daily,
        )
        from trading_system.storage.research import SameDatabaseError, open_crypto_store

        settings = load_settings()
        pairs = (
            [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            if args.symbols
            else list(CRYPTO_UNIVERSE)
        )
        try:
            repo = open_crypto_store(
                settings.crypto_database_url,
                settings.database_url,
                settings.research_database_url,
            )
        except SameDatabaseError as e:
            print(f"fetch-crypto-daily error: {e}")
            return 1
        print(f"Updating {len(pairs)} pairs, daily bars from 2021-01-01 (no key needed)...")
        crypto_report = update_crypto_daily(
            CryptoDailyFeed(), repo, pairs, now=datetime.now(timezone.utc)
        )
        print(f"1d: {crypto_report.rows_written:,} rows written")
        if crypto_report.no_data:
            print("No data from Alpaca for: " + ", ".join(sorted(crypto_report.no_data)))
        span = repo.span(MARKET_COIN, "1d")
        if span is not None:
            print(f"{MARKET_COIN}: {span[0]:%Y-%m-%d} to {span[1]:%Y-%m-%d}")
        return 0
    except Exception as e:
        print(f"fetch-crypto-daily error: {e}")
        return 1
