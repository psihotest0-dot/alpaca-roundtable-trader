"""Checks, reports, exports and the backup."""

import argparse
from collections.abc import Callable

from pydantic import ValidationError

from trading_system.config import Settings


def inject_offline_dummy_keys() -> None:
    """Puts dummy Alpaca keys in the environment where there are none, for commands that only read
    our own files."""
    import os

    os.environ["ALPACA_API_KEY"] = os.environ.get("ALPACA_API_KEY", "dummy_offline_key")
    os.environ["ALPACA_SECRET_KEY"] = os.environ.get("ALPACA_SECRET_KEY", "dummy_offline_secret")


def validate_config(_args: argparse.Namespace, _load_settings: Callable[[], Settings]) -> int:
    """`validate-config`: prints what is wrong with the settings; 1 if they are not valid."""
    from trading_system.config_check import check_config

    config_report = check_config()
    for warning in config_report.warnings:
        print(f"WARNING: {warning}")
    if config_report.valid:
        print("Configuration is valid.")
        return 0
    print("Configuration is NOT valid:")
    for error in config_report.errors:
        print(f"  - {error}")
    return 1


def doctor(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`doctor`: checks the settings and, with --network, Alpaca, the corporate actions and the
    Oracle's backend."""
    try:
        from trading_system.config_check import unknown_key_warnings

        settings = load_settings()
        for warning in unknown_key_warnings():
            print(f"WARNING: {warning}")
        print("Local configuration is valid.")

        if args.network:
            print("Running network checks...")
            try:
                from trading_system.broker.alpaca_broker import AlpacaBroker

                broker = AlpacaBroker(settings)
                clock = broker.get_clock()
                print(
                    f"Broker connection successful. Market is currently {'open' if clock.is_open else 'closed'}."
                )
            except Exception as e:
                print(f"Network check failed: {e}")
                return 1
            # Advisory: an event on what we hold is a warning to read, not a broken system.
            try:
                from datetime import datetime, timezone

                from trading_system.data.corporate_actions import (
                    CorporateActionsFeed,
                    check_holdings,
                )
                from trading_system.risk.daily_equity import trading_day

                for line in check_holdings(
                    CorporateActionsFeed(settings),
                    broker,
                    trading_day(datetime.now(timezone.utc)),
                ):
                    print(line)
            except Exception as e:
                print(f"Corporate actions could not be checked (advisory only): {e}")
            from trading_system.oracle.checks import ping_backend

            ping = ping_backend(settings)
            if ping is None:
                print("Oracle: not using the backend (ORACLE_ENABLED / ORACLE_PROVIDER).")
            elif ping.ok:
                print(
                    f"Oracle backend reachable at {settings.oracle_backend_url}; the token "
                    f"is accepted (mode: {settings.oracle_mode})."
                )
            else:
                print(f"Oracle backend check failed ({ping.kind}): {ping.detail}")
                return 1
        return 0
    except ValidationError as e:
        print(f"Configuration validation failed:\n{e}")
        return 1


def health(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`health`: the container's healthcheck; 1 if the loop, or the Oracle it needs, is not well."""
    try:
        from datetime import datetime, timezone
        from pathlib import Path

        from trading_system.observability.health import evaluate_heartbeat
        from trading_system.runtime.heartbeat import read_heartbeat

        from trading_system.oracle.checks import health_findings

        inject_offline_dummy_keys()
        settings = load_settings()
        verdict = evaluate_heartbeat(
            read_heartbeat(Path(settings.heartbeat_path)), datetime.now(timezone.utc)
        )
        oracle_problems, oracle_warnings = health_findings(settings)
    except Exception as e:
        print(f"UNHEALTHY: could not judge the heartbeat: {e}")
        return 1
    problems = list(verdict.reasons) + oracle_problems
    if verdict.healthy and not oracle_problems:
        print("healthy" + "".join(f" (warning: {w})" for w in oracle_warnings))
        return 0
    print("UNHEALTHY: " + "; ".join(problems))
    return 1


def oracle_probe(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`oracle-probe`: one test question to the Oracle, step by step."""
    try:
        from trading_system.oracle.checks import run_probe
        from trading_system.storage.database import get_engine, get_session_factory

        inject_offline_dummy_keys()
        settings = load_settings()
        symbol = (args.symbol or (settings.watchlist_symbols or ["AAPL"])[0]).upper()
        probe = run_probe(settings, get_session_factory(get_engine(settings.database_url)), symbol)
    except Exception as e:
        print(f"Probe error: {type(e).__name__}: {e}")
        return 1
    for line in probe.lines:
        print(line)
    return 0 if probe.ok else 1


def report(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`report`: one trading day in numbers."""
    try:
        from datetime import date, datetime, timezone

        from trading_system.observability.report import (
            build_daily_report,
            format_daily_report,
        )
        from trading_system.risk.daily_equity import trading_day
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import StateRepository

        inject_offline_dummy_keys()
        settings = load_settings()
        day = (
            date.fromisoformat(args.date) if args.date else trading_day(datetime.now(timezone.utc))
        )
        factory = get_session_factory(get_engine(settings.database_url))
        print(
            format_daily_report(
                build_daily_report(factory, day, StateRepository(factory).get_state())
            )
        )
        return 0
    except ValueError as e:
        print(f"Report error: {e} (the date is YYYY-MM-DD)")
        return 1
    except Exception as e:
        print(f"Report error: {e}")
        return 1


def equity_check(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`equity-check`: our journal's equity against Alpaca's history; 1 if they differ."""
    try:
        from trading_system.broker.alpaca_broker import AlpacaBroker
        from trading_system.observability.equity_check import (
            alpaca_equity_by_day,
            compare_equity,
            format_equity_check,
            journal_equity_by_day,
        )
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import AuditRepository

        if args.days < 1:
            print("equity-check error: --days must be at least 1")
            return 1
        settings = load_settings()
        alpaca_days = alpaca_equity_by_day(AlpacaBroker(settings).get_portfolio_history(args.days))
        if not alpaca_days:
            print("Alpaca returned no equity history for the period.")
            return 1
        journal = AuditRepository(get_session_factory(get_engine(settings.database_url)))
        equity_check = compare_equity(
            alpaca_days, journal_equity_by_day(journal, min(alpaca_days), max(alpaca_days))
        )
        print(format_equity_check(equity_check))
        return 0 if equity_check.ok else 1
    except Exception as e:
        print(f"equity-check error: {e}")
        return 1


def corporate_actions(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`corporate-actions`: the splits, mergers and spin-offs around today for our symbols."""
    try:
        from datetime import datetime, timedelta, timezone

        from trading_system.broker.alpaca_broker import AlpacaBroker
        from trading_system.data.corporate_actions import (
            CorporateActionsFeed,
            format_events,
            held_symbols,
        )
        from trading_system.data.universe import research_universe
        from trading_system.risk.daily_equity import trading_day

        if args.ahead < 0 or args.back < 0:
            print("corporate-actions error: --ahead and --back cannot be negative")
            return 1
        settings = load_settings()
        if args.symbols:
            names = sorted({s.strip().upper() for s in args.symbols.split(",") if s.strip()})
        elif args.universe:
            names = sorted(set(research_universe()) | set(settings.watchlist_symbols))
        else:
            names = sorted(
                set(held_symbols(AlpacaBroker(settings))) | set(settings.watchlist_symbols)
            )
        today = trading_day(datetime.now(timezone.utc))
        first, last = today - timedelta(days=args.back), today + timedelta(days=args.ahead)
        found = CorporateActionsFeed(settings).events(names, first, last)
        print(f"Corporate actions for {len(names)} symbol(s), {first} to {last}:")
        print(format_events(found) if found else "  nothing found.")
        print(
            "Alpaca lists an event only a few weeks before it happens, so 'nothing found' is "
            "not a promise that nothing will happen. Dividends are left out (the prices are "
            "adjusted for them)."
        )
        return 0
    except Exception as e:
        print(f"corporate-actions error: {e}")
        return 1


def export_oracle_decisions(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`export-oracle-decisions`: writes the recorded decisions to a file for the backtest."""
    try:
        import json

        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import OracleDecisionRepository

        settings = load_settings()
        repository = OracleDecisionRepository(
            get_session_factory(get_engine(settings.database_url))
        )
        decisions = repository.replay_export()
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(decisions, f, indent=2, sort_keys=True)
        decided = sum(1 for d in decisions.values() if d["final"])
        print(
            f"Wrote {len(decisions)} signals to {args.out} "
            f"({decided} decided, {len(decisions) - decided} undecided: no trade)."
        )
        return 0
    except Exception as e:
        print(f"Export error: {e}")
        return 1


def backup_db(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`backup-db`: writes a checked, compressed archive of a database and drops the oldest ones."""
    try:
        from pathlib import Path

        from trading_system.storage.backup import BackupError, backup_database

        # Only the database location is needed: no Alpaca keys, so the container that
        # takes the backups is not given any.
        inject_offline_dummy_keys()
        settings = load_settings()
        try:
            archive = backup_database(
                args.database_url or settings.database_url,
                Path(args.out),
                keep=args.keep,
                name=args.name,
            )
        except (BackupError, ValueError) as e:
            print(f"Backup FAILED: {e}")
            return 1
        print(
            f"Backup written: {archive.path} ({archive.size_bytes / 1e6:.1f} MB); "
            f"{archive.kept} kept, {len(archive.removed)} old removed."
        )
        return 0
    except Exception as e:
        print(f"Backup FAILED: {e}")
        return 1
