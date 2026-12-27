"""The command line: `python -m trading_system <command>`. The commands are in commands/."""

import argparse
import sys
from collections.abc import Callable
from typing import Optional, Sequence

from trading_system.commands import backtests, checks, downloads, loops, research
from trading_system.commands.parser import create_parser
from trading_system.config import Settings

Command = Callable[[argparse.Namespace, Callable[[], Settings]], int]

COMMANDS: dict[str, Command] = {
    "validate-config": checks.validate_config,
    "doctor": checks.doctor,
    "backtest": backtests.backtest,
    "fetch-history": downloads.fetch_history,
    "fetch-observe": downloads.fetch_observe,
    "fetch-daily": downloads.fetch_daily,
    "fetch-news": downloads.fetch_news,
    "measure-signals": research.measure_signals,
    "fetch-crypto-daily": downloads.fetch_crypto_daily,
    "measure-crypto": research.measure_crypto,
    "judge-oracle": research.judge_oracle,
    "news-events": research.news_events,
    "judge-candidates": research.judge_candidates,
    "measure-intraday": research.measure_intraday,
    "forward-record": research.forward,
    "forward-report": research.forward,
    "run": loops.run,
    "observe": loops.observe,
    "fractional-run": loops.fractional_run,
    "fractional-report": loops.fractional_report,
    "paper-report": research.paper_report,
    "fractional-resume": loops.fractional_resume,
    "pause-entries": loops.pause_entries,
    "reconcile": loops.reconcile,
    "resume-entries": loops.resume_entries,
    "export-oracle-decisions": checks.export_oracle_decisions,
    "oracle-probe": checks.oracle_probe,
    "status": loops.status,
    "compare-strategies": backtests.compare_strategies,
    "report": checks.report,
    "corporate-actions": checks.corporate_actions,
    "equity-check": checks.equity_check,
    "health": checks.health,
    "backup-db": checks.backup_db,
}

LOG_FILE = "var/alpaca_trading.log"


def log_file_for(command: Optional[str]) -> Optional[str]:
    """Only the long-running loop writes the log file. A short command (a healthcheck every
    minute, `status`, `report`) that also opened it would add a handler for a few seconds to a
    file that is being rotated under it; its output goes to the console only. A second loop on the
    same volume needs a LOG_FILE of its own (compose.yaml)."""
    if command != "run":
        return None
    try:
        return Settings().log_file
    except Exception:  # what is wrong with the settings is said later, by the command itself
        return LOG_FILE


def log_level() -> int:
    """LOG_LEVEL from the settings. INFO when the settings cannot be read: the logger is set up
    before any command, also before `validate-config`, which reports what is wrong with them."""
    import logging

    try:
        return logging.getLevelNamesMapping()[Settings().log_level]
    except Exception:
        return logging.INFO


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Runs one command and returns its exit code; without one, prints the help."""
    from trading_system.observability.logging import setup_json_logger

    parser = create_parser()
    args = parser.parse_args(argv)

    setup_json_logger("", level=log_level(), log_file=log_file_for(args.command))

    if args.command:
        return COMMANDS[args.command](args, Settings)
    print("Alpaca Roundtable Trader MVP Skeleton")
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
