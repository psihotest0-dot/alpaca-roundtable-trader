"""Measurements, forward records and judgements of the experiments."""

import argparse
from collections.abc import Callable

from trading_system.config import Settings


def measure_signals(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`measure-signals`: measures a daily signal on the development part and counts it as a
    trial."""
    try:
        from trading_system.research.measure import (
            MIN_UNIVERSE,
            ROUND_TRIP_COST,
            development_note,
            format_measurement,
            measure,
        )
        from trading_system.research.panel import big_moves, load_panel
        from trading_system.research.signals import SIGNALS, with_regime_filter
        from trading_system.research.trials import record_trial, trial_counts
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import AuditRepository
        from trading_system.storage.research import SameDatabaseError, open_research_store

        settings = load_settings()
        if args.signal not in SIGNALS:
            print(
                f"measure-signals error: unknown signal {args.signal!r}; "
                f"known: {', '.join(sorted(SIGNALS))}"
            )
            return 1
        signal = SIGNALS[args.signal]
        horizons = (
            tuple(int(h) for h in args.horizons.split(",") if h.strip())
            if args.horizons
            else signal.horizons
        )
        cost = ROUND_TRIP_COST if args.cost is None else args.cost
        only_symbols = (
            [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            if args.symbols
            else None
        )
        try:
            repo = open_research_store(settings.research_database_url, settings.database_url)
        except SameDatabaseError as e:
            print(f"measure-signals error: {e}")
            return 1
        panel = load_panel(repo, only_symbols)
        if len(panel.symbols) < MIN_UNIVERSE:
            print(
                f"measure-signals error: only {len(panel.symbols)} stocks have daily bars "
                f"(need {MIN_UNIVERSE}); run `fetch-daily` first"
            )
            return 1
        print(development_note())
        print(f"{len(panel.symbols)} stocks, {panel.dates[0].date()} to {panel.dates[-1].date()}")
        moves = big_moves(panel)
        if moves:
            print(
                f"Daily moves beyond 30% still in the data ({len(moves)}): "
                + ", ".join(f"{s} {d} {m * 100:+.0f}%" for s, d, m in moves[:6])
            )
        on = signal.build(panel)
        if args.regime_filter:
            on = with_regime_filter(on, panel, args.regime_filter)
        audit = AuditRepository(get_session_factory(get_engine(settings.database_url)))
        for horizon in horizons:
            measurement = measure(panel, on, signal=signal.name, horizon=horizon, cost=cost)
            print()
            print(format_measurement(measurement))
            if not signal.control:
                record_trial(
                    audit,
                    measurement,
                    regime_filter=args.regime_filter,
                    universe_size=len(panel.symbols),
                )
        runs, distinct = trial_counts(audit)
        print()
        print(
            "Control, not counted as a variant."
            if signal.control
            else f"Variants tried so far: {distinct} ({runs} runs)."
        )
        return 0
    except Exception as e:
        print(f"measure-signals error: {e}")
        return 1


def measure_crypto(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`measure-crypto`: the same for the crypto pairs, with a count of their own."""
    try:
        from trading_system.research.crypto import (
            CRYPTO_RULES,
            CRYPTO_SIGNALS,
            ROUND_TRIP_COST,
            development_note,
            load_crypto_panel,
        )
        from trading_system.research.measure import format_measurement, measure
        from trading_system.research.trials import CRYPTO, record_trial, trial_counts
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import AuditRepository
        from trading_system.storage.research import SameDatabaseError, open_crypto_store

        settings = load_settings()
        if args.signal not in CRYPTO_SIGNALS:
            print(
                f"measure-crypto error: unknown signal {args.signal!r}; "
                f"known: {', '.join(sorted(CRYPTO_SIGNALS))}"
            )
            return 1
        signal = CRYPTO_SIGNALS[args.signal]
        horizons = (
            tuple(int(h) for h in args.horizons.split(",") if h.strip())
            if args.horizons
            else signal.horizons
        )
        try:
            repo = open_crypto_store(
                settings.crypto_database_url,
                settings.database_url,
                settings.research_database_url,
            )
        except SameDatabaseError as e:
            print(f"measure-crypto error: {e}")
            return 1
        panel = load_crypto_panel(repo)
        if len(panel.symbols) < CRYPTO_RULES.min_universe:
            print(
                f"measure-crypto error: only {len(panel.symbols)} coins have daily bars "
                f"(need {CRYPTO_RULES.min_universe}); run `fetch-crypto-daily` first"
            )
            return 1
        print(development_note())
        print(
            f"{len(panel.symbols)} coins, {panel.dates[0].date()} to {panel.dates[-1].date()} "
            f"(zero-volume bars are treated as missing); cost {ROUND_TRIP_COST * 100:.2f}% "
            "a round trip"
        )
        on = signal.build(panel)
        audit = AuditRepository(get_session_factory(get_engine(settings.database_url)))
        for horizon in horizons:
            measurement = measure(
                panel,
                on,
                signal=signal.name,
                horizon=horizon,
                cost=ROUND_TRIP_COST,
                rules=CRYPTO_RULES,
            )
            print()
            print(format_measurement(measurement))
            if not signal.control:
                record_trial(
                    audit,
                    measurement,
                    regime_filter=None,
                    universe_size=len(panel.symbols),
                    market=CRYPTO,
                )
        runs, distinct = trial_counts(audit, CRYPTO)
        print()
        print(
            "Control, not counted as a variant."
            if signal.control
            else f"Crypto variants tried so far (counter C): {distinct} ({runs} runs)."
        )
        return 0
    except Exception as e:
        print(f"measure-crypto error: {e}")
        return 1


def measure_intraday(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`measure-intraday`: the same for a signal held to the close of the day."""
    try:
        import numpy as np

        from trading_system.data.universe import observation_universe
        from trading_system.research.intraday import (
            BUILDERS,
            CONTROLS,
            development_note as intraday_note,
            format_intraday,
            load_bars,
            measure_intraday,
            record_intraday_trial,
        )
        from trading_system.research.measure import MIN_UNIVERSE, ROUND_TRIP_COST
        from trading_system.research.trials import trial_counts
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import AuditRepository
        from trading_system.storage.research import SameDatabaseError, open_observe_store

        settings = load_settings()
        if args.signal not in BUILDERS:
            print(
                f"measure-intraday error: unknown signal {args.signal!r}; "
                f"known: {', '.join(sorted(BUILDERS))}"
            )
            return 1
        try:
            repo = open_observe_store(settings.observe_database_url, settings.database_url)
        except SameDatabaseError as e:
            print(f"measure-intraday error: {e}")
            return 1
        bars = load_bars(repo, observation_universe(settings.watchlist_symbols))
        stocks = int(np.isfinite(bars.close).any(axis=(0, 1)).sum())
        if stocks < MIN_UNIVERSE:
            print(
                f"measure-intraday error: only {stocks} stocks have 15-minute bars "
                f"(need {MIN_UNIVERSE}); run `fetch-observe` first"
            )
            return 1
        print(intraday_note())
        print(f"{stocks} stocks, {bars.days[0].date()} to {bars.days[-1].date()}")
        m = measure_intraday(
            bars, args.signal, cost=ROUND_TRIP_COST if args.cost is None else args.cost
        )
        print()
        print(format_intraday(m))
        audit = AuditRepository(get_session_factory(get_engine(settings.database_url)))
        if args.signal not in CONTROLS:
            record_intraday_trial(audit, m, universe_size=stocks)
        runs, distinct = trial_counts(audit)
        print()
        print(
            "Control, not counted as a variant."
            if args.signal in CONTROLS
            else f"Variants tried so far: {distinct} ({runs} runs)."
        )
        return 0
    except Exception as e:
        print(f"measure-intraday error: {e}")
        return 1


def forward(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`forward-record` and `forward-report`: writes down today's picks, or judges the recorded
    ones."""
    try:
        from datetime import datetime, timezone

        from trading_system.research.forward import evaluate, format_report, record_picks
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import AuditRepository
        from trading_system.storage.research import SameDatabaseError, open_research_store

        settings = load_settings()
        try:
            repo = open_research_store(settings.research_database_url, settings.database_url)
        except SameDatabaseError as e:
            print(f"{args.command} error: {e}")
            return 1
        audit = AuditRepository(get_session_factory(get_engine(settings.database_url)))
        now = datetime.now(timezone.utc)
        if args.command == "forward-record":
            print(record_picks(audit, repo, now).line())
        else:
            print(format_report(evaluate(audit, repo, now)))
        return 0
    except Exception as e:
        print(f"{args.command} error: {type(e).__name__}: {e}")
        return 1


def judge_oracle(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`judge-oracle`: the registered questions about the Oracle; may use up a look."""
    try:
        from datetime import datetime, timezone

        from trading_system.oracle.judge import (
            format_judgement,
            format_not_approved,
            judge,
            judge_not_approved,
        )
        from trading_system.oracle.yardstick import (
            format_near_move,
            format_rule_question,
            judge_yardstick,
        )
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import (
            AuditRepository,
            OracleDecisionRepository,
        )
        from trading_system.storage.research import SameDatabaseError, open_observe_store

        settings = load_settings()
        factory = get_session_factory(get_engine(settings.database_url))
        try:
            candle_store = open_observe_store(settings.observe_database_url, settings.database_url)
        except SameDatabaseError as e:
            print(f"judge-oracle error: {e}")
            return 1
        oracle_repo = OracleDecisionRepository(factory)
        audit_repo = AuditRepository(factory)
        now = datetime.now(timezone.utc)
        judgement = judge(factory, oracle_repo, candle_store, audit_repo, settings, now)
        print(format_judgement(judgement))
        print()
        print(
            format_not_approved(
                judge_not_approved(factory, oracle_repo, candle_store, audit_repo, settings, now)
            )
        )
        by_rule, near_move = judge_yardstick(factory, oracle_repo, candle_store, audit_repo, now)
        print()
        print(format_rule_question(by_rule))
        print()
        print(format_near_move(near_move))
        return 0
    except Exception as e:
        print(f"judge-oracle error: {type(e).__name__}: {e}")
        return 1


def judge_candidates(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`judge-candidates`: the forward candidates, the two exits and the overlays; may use up a
    look."""
    try:
        from datetime import datetime, timezone

        from trading_system.research.atr_candidate import format_atr_exit, judge_atr_exit
        from trading_system.research.candidates import (
            format_candidates,
            judge_candidates,
        )
        from trading_system.research.overlays import format_overlays, judge_overlays
        from trading_system.research.paper_report import DailyBars
        from trading_system.research.trailing_candidate import (
            format_trailing_exit,
            judge_trailing_exit,
        )
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import AuditRepository
        from trading_system.storage.research import SameDatabaseError, open_observe_store

        settings = load_settings()
        factory = get_session_factory(get_engine(settings.database_url))
        try:
            candle_store = open_observe_store(settings.observe_database_url, settings.database_url)
        except SameDatabaseError as e:
            print(f"judge-candidates error: {e}")
            return 1
        audit = AuditRepository(factory)
        now = datetime.now(timezone.utc)

        from trading_system.data.alpaca_data import AlpacaData

        def make_data() -> AlpacaData:
            return AlpacaData(settings)

        # The daily bars of the nights (plan section 16.2): fetched only in a look, once a symbol.
        daily = DailyBars(make_data, now)
        print(format_candidates(judge_candidates(audit, candle_store, settings, now, daily)))
        print()
        print(format_atr_exit(judge_atr_exit(audit, candle_store, settings, now, daily)))
        print()
        print(format_trailing_exit(judge_trailing_exit(audit, candle_store, settings, now, daily)))
        print()
        print(format_overlays(judge_overlays(audit, candle_store, settings, now)))
        return 0
    except Exception as e:
        print(f"judge-candidates error: {type(e).__name__}: {e}")
        return 1


def news_events(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`news-events`: what the event register read in the news of the last days."""
    try:
        from datetime import datetime, timezone
        from pathlib import Path

        from trading_system.data.company_names import COMPANY_NAMES
        from trading_system.oracle.events_report import format_register, read_register
        from trading_system.storage.news import open_news_store

        settings = load_settings()
        store = open_news_store(settings.news_database_url, settings.database_url)
        register = read_register(
            store,
            COMPANY_NAMES,
            datetime.now(timezone.utc),
            max(args.days, 1),
            Path(settings.heartbeat_path).parent / "earnings_calendar.json",
        )
        print(format_register(register, args.sample, args.seed))
        return 0
    except Exception as e:
        print(f"news-events error: {type(e).__name__}: {e}")
        return 1


def paper_report(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`paper-report`: the report on the closed paper trades (research/paper_report.py)."""
    try:
        from trading_system.research.paper_report import run as run_paper_report

        print(run_paper_report(load_settings()))
        return 0
    except Exception as e:
        print(f"paper-report error: {type(e).__name__}: {e}")
        return 1
