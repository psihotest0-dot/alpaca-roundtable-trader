"""The long-running loops and the commands that steer or show them."""

import argparse
from collections.abc import Callable

from pydantic import ValidationError

from trading_system.config import Settings


def run(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`run`: the trading loop, dry-run or with real paper orders (`--paper`)."""
    is_paper = getattr(args, "paper", False)
    mode = "Paper" if is_paper else "Dry-Run"
    print(f"Starting Orchestrator in {mode} mode...")
    try:
        from trading_system.runtime.orchestrator import Orchestrator

        settings = load_settings()

        # Use appropriate repo logic here
        orchestrator = Orchestrator(settings)

        # Simple simulation for CLI demo
        print("Orchestrator running. (Press Ctrl+C to stop)")
        # None leaves it to the PAUSE_ON_SHUTDOWN setting; the flag can only add a pause.
        orchestrator.run(is_paper, pause_on_shutdown=True if args.pause_on_exit else None)
        return 0
    except ValidationError as e:
        print(f"Configuration validation failed:\n{e}")
        return 1
    except KeyboardInterrupt:
        print("Shutting down Orchestrator gracefully...")
        return 0
    except Exception as e:
        print(f"Run error: {e}")
        return 1


def observe(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`observe`: the Oracle observer, which places no orders."""
    print("Starting the Oracle observer (no orders)...")
    try:
        from trading_system.runtime.orchestrator import Orchestrator

        Orchestrator(load_settings()).run_observation()
        return 0
    except ValidationError as e:
        print(f"Configuration validation failed: {e}")
        return 1
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        print(f"Observe error: {type(e).__name__}: {e}")
        return 1


def fractional_run(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`fractional-run`: the fractional trial in the second paper account."""
    print("Starting the fractional paper trial (real paper orders in the SECOND account)...")
    try:
        from trading_system.runtime.orchestrator import Orchestrator

        Orchestrator(load_settings()).run_fractional()
        return 0
    except ValidationError as e:
        print(f"Configuration validation failed: {e}")
        return 1
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        print(f"fractional-run error: {type(e).__name__}: {e}")
        return 1


def fractional_report(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`fractional-report`: the trial's journal against its written criteria."""
    try:
        from datetime import datetime, timezone

        from trading_system.fractional.report import build as build_fractional
        from trading_system.fractional.report import format_report as format_fractional
        from trading_system.storage.database import get_engine, get_session_factory
        from trading_system.storage.repositories import AuditRepository

        settings = load_settings()
        audit = AuditRepository(get_session_factory(get_engine(settings.database_url)))
        print(format_fractional(build_fractional(audit, datetime.now(timezone.utc))))
        return 0
    except Exception as e:
        print(f"fractional-report error: {type(e).__name__}: {e}")
        return 1


def fractional_resume(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`fractional-resume`: lifts the trial's halt if every position has a standing stop."""
    try:
        from datetime import datetime, timezone

        from trading_system.runtime.orchestrator import Orchestrator

        cycle = Orchestrator(load_settings()).build_fractional_cycle()
        missing = cycle.resume(datetime.now(timezone.utc))
        if missing:
            print("Not resumed: no standing stop for " + ", ".join(missing))
            return 1
        print("The fractional entries are resumed (every position has a standing stop).")
        return 0
    except Exception as e:
        print(f"fractional-resume error: {type(e).__name__}: {e}")
        return 1


def pause_entries(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`pause-entries`: stops new entries until they are resumed."""
    print("Pausing entries...")
    try:
        from trading_system.runtime.orchestrator import Orchestrator

        settings = load_settings()
        orchestrator = Orchestrator(settings)
        orchestrator.pause_entries()
        return 0
    except Exception as e:
        print(f"Pause error: {e}")
        return 1


def resume_entries(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`resume-entries`: lifts the halt after comparing the account with our records, or by
    force."""
    print("Resuming entries...")
    try:
        from trading_system.runtime.account_check import format_account_check
        from trading_system.runtime.orchestrator import Orchestrator

        settings = load_settings()
        orchestrator = Orchestrator(settings)
        resumed, looked = orchestrator.resume_entries_checked(force=args.force)
        if looked is None:
            print("Entries are not halted; nothing to resume.")
            return 0
        print(format_account_check(looked))
        if resumed:
            print(
                "Entries resumed." + ("" if looked.ok else " (Forced: the problems above stand.)")
            )
            return 0
        print(
            "Entries stay halted. Put the problems right and run this again, or use "
            "--force if you have seen them and want to go on."
        )
        return 1
    except Exception as e:
        print(f"Resume error: {e}")
        return 1


def reconcile(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`reconcile`: compares the account with our records; 1 if something is wrong."""
    print("Comparing the account with our records...")
    try:
        from trading_system.runtime.account_check import format_account_check
        from trading_system.runtime.orchestrator import Orchestrator

        settings = load_settings()
        check = Orchestrator(settings).reconcile_now()
        print(format_account_check(check))
        return 0 if check.ok else 1
    except Exception as e:
        print(f"Reconcile error: {e}")
        return 1


def status(_args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`status`: prints the halt, its reason and the day's start equity."""
    print("Fetching system status...")
    try:
        from trading_system.runtime.orchestrator import Orchestrator

        settings = load_settings()
        orchestrator = Orchestrator(settings)
        orchestrator.status()
        return 0
    except Exception as e:
        print(f"Status error: {e}")
        return 1
