"""The commands, their options and their help texts."""

import argparse


def create_parser() -> argparse.ArgumentParser:
    """The parser of the command line, with every command and its options."""
    parser = argparse.ArgumentParser(
        description="Alpaca Roundtable Trader - Automated paper trading system."
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # validate-config command
    subparsers.add_parser(
        "validate-config", help="Validates the local configuration without making network requests"
    )

    # doctor command
    doctor_parser = subparsers.add_parser("doctor", help="Runs system checks (local by default).")
    doctor_parser.add_argument(
        "--network",
        action="store_true",
        help="Perform read-only network checks against Alpaca/Oracle.",
    )

    # backtest command
    backtest_parser = subparsers.add_parser(
        "backtest", help="Replays the stored candles (see fetch-history) through the strategy."
    )
    backtest_parser.add_argument(
        "--days",
        type=int,
        default=60,
        help="How many days of stored candles to replay. The first days are only warm-up.",
    )
    backtest_parser.add_argument(
        "--replay-oracle",
        type=str,
        help="Path to JSON file containing historical Oracle decisions.",
    )
    backtest_parser.add_argument(
        "--strategy",
        default="trend_cross",
        help="Which strategy to replay (default trend_cross, the one the live loop runs). "
        "See compare-strategies for the choices.",
    )
    backtest_parser.add_argument(
        "--windows",
        type=int,
        default=4,
        help="Cut the replay into this many consecutive periods and report each (default 4).",
    )
    backtest_parser.add_argument(
        "--cost-sweep",
        action="store_true",
        help="Also replay at higher slippage (0 to 0.2 % a side) to see how fragile the result is.",
    )
    backtest_parser.add_argument(
        "--atr-stop",
        type=float,
        help="A CANDIDATE (research plan, section 13.1): stop at this many ATRs instead of the live "
        "percentage. Needs --atr-target. The live loop does not read it.",
    )
    backtest_parser.add_argument(
        "--atr-target",
        type=float,
        help="The target at this many ATRs instead of the live percentage. Needs --atr-stop.",
    )

    # compare-strategies command
    compare_parser = subparsers.add_parser(
        "compare-strategies",
        help="Replays several strategies on the same stored candles and costs, side by side.",
    )
    compare_parser.add_argument("--days", type=int, default=90, help="Days of candles to replay.")
    compare_parser.add_argument(
        "--strategies", type=str, help="Comma-separated names. Default: all of them."
    )

    # fetch-history command
    history_parser = subparsers.add_parser(
        "fetch-history", help="Downloads candles from Alpaca into the database."
    )
    history_parser.add_argument(
        "--days", type=int, default=180, help="How far back the stored history should reach."
    )
    history_parser.add_argument(
        "--symbols", type=str, help="Comma-separated symbols. Default: the WATCHLIST."
    )

    # fetch-observe command
    observe_fetch_parser = subparsers.add_parser(
        "fetch-observe",
        help="Downloads or updates the 15-minute and 1-hour bars of the observation universe "
        "(~155 symbols) into var/observe.db.",
    )
    observe_fetch_parser.add_argument(
        "--days", type=int, default=180, help="How far back the stored history should reach."
    )

    # fetch-daily command
    daily_parser = subparsers.add_parser(
        "fetch-daily",
        help="Downloads daily bars of the research universe (full-market feed) into research.db.",
    )
    daily_parser.add_argument(
        "--since",
        type=str,
        default="2016-01-01",
        help="First day of history, YYYY-MM-DD. The full-market feed starts on 2016-01-04.",
    )
    daily_parser.add_argument(
        "--symbols",
        type=str,
        help="Comma-separated symbols. Default: the research universe (data/universe.py).",
    )

    # fetch-news command
    news_parser = subparsers.add_parser(
        "fetch-news", help="Brings the news cache (news.db) up to date from Alpaca's news API."
    )
    news_parser.add_argument(
        "--days",
        type=int,
        help="Fetch this many days back (a backfill). Default: from the newest stored article.",
    )
    news_parser.add_argument(
        "--symbols",
        type=str,
        help="Comma-separated symbols. Default: the research universe and the WATCHLIST.",
    )

    # measure-signals command (the research modules are imported only when it runs: the
    # health check starts this program every minute and should not pay for pandas)
    measure_parser = subparsers.add_parser(
        "measure-signals",
        help="Measures what prices do after a signal (development part of the daily bars only).",
    )
    measure_parser.add_argument(
        "--signal",
        required=True,
        help="momentum_12_1, reversal_1w or random_tenth (a control that must show nothing).",
    )
    measure_parser.add_argument(
        "--horizons",
        type=str,
        help="Comma-separated trading days held. Default: the signal's own (research/signals.py).",
    )
    measure_parser.add_argument(
        "--regime-filter",
        help="Count the signal only on days the market is in this regime: spy200.",
    )
    measure_parser.add_argument(
        "--cost",
        type=float,
        default=None,
        help="Round-trip cost as a fraction (default 0.001 = 0.10 %%).",
    )
    measure_parser.add_argument(
        "--symbols", type=str, help="Comma-separated symbols. Default: the research universe."
    )

    # fetch-crypto-daily / measure-crypto: the crypto research (docs/strategy-research-plan.md,
    # section 15). Their own file, their own count of variants; nothing trades.
    crypto_fetch_parser = subparsers.add_parser(
        "fetch-crypto-daily",
        help="Downloads the daily bars of the crypto research coins into crypto.db (free, no key "
        "needed; history from 2021-01-01).",
    )
    crypto_fetch_parser.add_argument(
        "--symbols",
        type=str,
        help="Comma-separated pairs, e.g. BTC/USD. Default: the seven coins of plan section 15.2.",
    )
    crypto_measure_parser = subparsers.add_parser(
        "measure-crypto",
        help="Measures what coins do after a crypto signal (development part of the daily bars "
        "only; needs `fetch-crypto-daily` first).",
    )
    crypto_measure_parser.add_argument(
        "--signal",
        required=True,
        help="crypto_trend_30, or random_half (a control that must show nothing).",
    )
    crypto_measure_parser.add_argument(
        "--horizons",
        type=str,
        help="Comma-separated days held. Default: the signal's own, 10 and 20.",
    )

    # judge-oracle command
    subparsers.add_parser(
        "judge-oracle",
        help="Judges the Oracle on its recorded shadow answers (docs/oracle-provider-task.md, "
        "section 5). Shows counts only until the minimum is reached; one look, then a second at "
        "double the minimum.",
    )

    # news-events command
    events_parser = subparsers.add_parser(
        "news-events",
        help="Shows what the event register reads in the stored news (docs/oracle-provider-task.md, "
        "section 5.8): counts by kind, a random sample to check by hand, and the earnings calendar's "
        "reports it missed. No price is read.",
    )
    events_parser.add_argument("--days", type=int, default=30, help="How far back. Default: 30.")
    events_parser.add_argument(
        "--sample", type=int, default=0, help="Print this many random events with their quotes."
    )
    events_parser.add_argument("--seed", type=int, default=0, help="Which random sample.")

    # judge-candidates command
    subparsers.add_parser(
        "judge-candidates",
        help="Judges the strategy candidates the observer runs forward in time "
        "(docs/strategy-research-plan.md, sections 12.1, 13.1, 14, 17 and 18). Shows counts only "
        "until the minimum is reached; at most two looks.",
    )

    # measure-intraday command (the research modules are imported only when it runs)
    intraday_parser = subparsers.add_parser(
        "measure-intraday",
        help="Measures what prices do in the hours after an intraday signal (development part of "
        "the 15-minute bars only; needs `fetch-observe` first).",
    )
    intraday_parser.add_argument(
        "--signal",
        required=True,
        help="orb_30m_long, or random_entry (a control that must show nothing).",
    )
    intraday_parser.add_argument(
        "--cost",
        type=float,
        default=None,
        help="Round-trip cost as a fraction (default 0.001 = 0.10 %%).",
    )

    # forward-record / forward-report: the weekly signal tested forward in time (no orders)
    subparsers.add_parser(
        "forward-record",
        help="Records today's picks of the weekly signal (and its control) once the day's bar is "
        "final. Safe to run every hour; places no order. See docs/strategy-research-plan.md, "
        "section 10.",
    )
    subparsers.add_parser(
        "forward-report",
        help="Judges the recorded picks as their prices arrive (same measurement as "
        "measure-signals); a verdict only after the pre-registered minimum time.",
    )

    # run command
    run_parser = subparsers.add_parser("run", help="Runs the trading system.")
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Run in dry-run mode (no live broker execution).",
    )
    run_parser.add_argument("--paper", action="store_true", help="Run in paper trading mode.")
    run_parser.add_argument(
        "--pause-on-exit",
        action="store_true",
        help="When stopped, pause new entries, so the next start waits for resume-entries "
        "(the PAUSE_ON_SHUTDOWN setting does the same for every run).",
    )

    # observe command
    subparsers.add_parser(
        "observe",
        help="Runs the Oracle observer: the live strategy over the observation universe, each "
        "signal put to the Oracle, NO order ever placed (needs `fetch-observe` first).",
    )

    # fractional paper trial (docs/fractional-paper-trial.md)
    subparsers.add_parser(
        "fractional-run",
        help="Runs the fractional paper trial: the live strategy's signals as REAL paper orders in "
        "the SECOND paper account, in fractions of a share (refuses to run on the live loop's key).",
    )
    subparsers.add_parser(
        "fractional-report",
        help="Reports what the fractional paper trial did and the written criteria of "
        "operational readiness (read-only).",
    )
    subparsers.add_parser(
        "paper-report",
        help="Reports what the real paper orders of this process's account did: operational numbers "
        "always, numbers about the result only from 300 closed trades (docs/strategy-research-plan.md, "
        "section 16; read-only).",
    )
    subparsers.add_parser(
        "fractional-resume",
        help="Lifts the halt of the fractional trial's entries if every position has a standing stop.",
    )

    # pause-entries command
    subparsers.add_parser("pause-entries", help="Halts the trading system, preventing new entries.")

    # resume-entries command
    resume_parser = subparsers.add_parser(
        "resume-entries",
        help="Lifts a halt after looking at the account again (positions protected, orders "
        "accounted for).",
    )
    resume_parser.add_argument(
        "--force",
        action="store_true",
        help="Resume even if the check finds problems (you have seen them and go on).",
    )

    # reconcile command
    subparsers.add_parser(
        "reconcile",
        help="Compares the account with our records (orders, positions, stops). Exit 0 if "
        "they agree, 1 if not.",
    )

    # export-oracle-decisions command
    export_parser = subparsers.add_parser(
        "export-oracle-decisions",
        help="Writes the recorded Oracle decisions as a file the backtest can replay.",
    )
    export_parser.add_argument("--out", required=True, help="Path of the JSON file to write.")

    # oracle-probe command
    probe_parser = subparsers.add_parser(
        "oracle-probe",
        help="Asks the Oracle backend about one ARTIFICIAL signal, to prove the road (token, "
        "network, record). Places no order. Run it in the container, where the database is.",
    )
    probe_parser.add_argument(
        "--symbol", help="A symbol for the artificial signal. Default: the first of the watchlist."
    )

    # status command
    subparsers.add_parser("status", help="Prints the current status of the trading system.")

    # report command
    report_parser = subparsers.add_parser(
        "report", help="What the system did on one New York trading day (default: today)."
    )
    report_parser.add_argument("--date", help="The day, YYYY-MM-DD (New York).")

    # corporate-actions command
    corporate_parser = subparsers.add_parser(
        "corporate-actions",
        help="Splits, spin-offs, mergers and renames that hit (or are about to hit) our stocks.",
    )
    corporate_parser.add_argument(
        "--symbols",
        help="Comma-separated symbols (default: the open positions and orders and the watchlist).",
    )
    corporate_parser.add_argument(
        "--universe",
        action="store_true",
        help="Look at the whole research universe plus the watchlist instead.",
    )
    corporate_parser.add_argument(
        "--ahead",
        type=int,
        default=30,
        help="Days ahead to look (default 30; Alpaca knows ~4 weeks).",
    )
    corporate_parser.add_argument(
        "--back", type=int, default=0, help="Days back to look (default 0)."
    )

    # equity-check command
    equity_parser = subparsers.add_parser(
        "equity-check",
        help="Compares our journal of the account's equity with Alpaca's end-of-day history.",
    )
    equity_parser.add_argument(
        "--days", type=int, default=30, help="How many days of Alpaca's history (default 30)."
    )

    # health command
    subparsers.add_parser(
        "health",
        help="Exit 0 if the trading loop is doing its job, 1 if not (for Docker's healthcheck).",
    )

    # backup-db command
    backup_parser = subparsers.add_parser(
        "backup-db",
        help="Writes a checked, compressed copy of the SQLite database and removes old copies.",
    )
    backup_parser.add_argument(
        "--out", default="var/backups", help="Folder for the archives (default: var/backups)."
    )
    backup_parser.add_argument(
        "--keep", type=int, default=28, help="How many of the newest archives to keep."
    )
    backup_parser.add_argument(
        "--database-url",
        default=None,
        help="The SQLite database to archive (default: DATABASE_URL, trading.db).",
    )
    backup_parser.add_argument(
        "--name",
        default="trading",
        help="The start of the archive names, <name>-YYYYMMDD-HHMMSS.db.gz (default: trading; "
        "paper3 for paper3.db). Each name keeps its own --keep newest.",
    )

    return parser
