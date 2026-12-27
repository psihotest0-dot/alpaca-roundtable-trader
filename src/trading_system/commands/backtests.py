"""Replays of the strategy over the stored candles."""

import argparse
from collections.abc import Callable

from pydantic import ValidationError

from trading_system.config import Settings


def backtest(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`backtest`: replays the stored candles and prints the result with its analysis."""
    print("Starting offline backtest...")
    try:
        # For backtest, we don't strictly need real API keys if they are just validated.
        # We bypass the strict check by providing dummy values just for the engine init.
        import os

        os.environ["ALPACA_API_KEY"] = os.environ.get("ALPACA_API_KEY", "dummy")
        os.environ["ALPACA_SECRET_KEY"] = os.environ.get("ALPACA_SECRET_KEY", "dummy")
        settings = load_settings()
        from trading_system.backtest.models import BacktestConfig
        from trading_system.backtest.engine import BacktestEngine
        from trading_system.backtest.loader import NoStoredCandles, load_candles
        from decimal import Decimal

        from trading_system.risk.entry_plan import AtrExit
        from trading_system.strategy.registry import get_strategy

        if (args.atr_stop is None) != (args.atr_target is None):
            print("--atr-stop and --atr-target go together.")
            return 1
        atr_exit = (
            None
            if args.atr_stop is None
            else AtrExit(Decimal(str(args.atr_stop)), Decimal(str(args.atr_target)))
        )
        try:
            strategy = get_strategy(args.strategy)
            df_15m, df_1h = load_candles(settings, args.days)
        except (ValueError, NoStoredCandles) as e:
            print(e)
            return 1
        symbols = list(df_15m)
        first = min(df["timestamp"].iloc[0] for df in df_15m.values())
        last = max(df["timestamp"].iloc[-1] for df in df_15m.values())
        print(f"Replaying {len(symbols)} symbols, {first:%Y-%m-%d} to {last:%Y-%m-%d}.")

        config = BacktestConfig(replay_oracle_path=args.replay_oracle)
        engine = BacktestEngine(
            settings, config, df_15m, df_1h, strategy=strategy, atr_exit=atr_exit
        )
        print(f"Strategy: {strategy.name} ({strategy.version})")
        if atr_exit is not None:
            print(
                f"ATR exit (a candidate): stop {atr_exit.stop_atr} ATR, target "
                f"{atr_exit.target_atr} ATR instead of the live percentages."
            )

        result = engine.run()

        print("\n=== Backtest Report ===")
        print(f"Initial Capital: ${result.initial_capital:,.2f}")
        print(f"Final Capital:   ${result.final_capital:,.2f}")
        print(f"Total Return:    {result.total_return_pct * 100:.2f}%")
        print(f"Max Drawdown:    {result.max_drawdown_pct * 100:.2f}%")
        print(f"Signals:         {result.signals}")
        print(f"Trade Count:     {result.trade_count}")
        print(f"Win Rate:        {result.win_rate * 100:.2f}%")
        print(f"Profit Factor:   {result.profit_factor:.2f}")
        print(f"Max Exposure:    {result.max_exposure_pct * 100:.2f}%")
        print(f"Fees Paid:       ${result.total_fees:,.2f}")
        print(f"Slippage Paid:   ${result.total_slippage:,.2f} (already inside the prices)")

        days = result.daily_returns()
        if days:
            best = max(days, key=lambda d: d[1])
            worst = min(days, key=lambda d: d[1])
            down = sum(1 for _, r in days if r < 0)
            print(f"Days:            {len(days)} ({down} down)")
            print(f"Best Day:        {best[1] * 100:+.2f}% ({best[0]})")
            print(f"Worst Day:       {worst[1] * 100:+.2f}% ({worst[0]})")

        if result.not_traded:
            print("\n=== Signals that did not become a trade ===")
            for reason, count in sorted(result.not_traded.items(), key=lambda kv: -kv[1]):
                print(f"- {reason}: {count}")

        from trading_system.backtest.analysis import (
            cost_sweep,
            format_analysis,
            format_cost_sweep,
            format_oracle_value,
            oracle_value,
        )

        print("\n" + format_analysis(result, periods=args.windows))
        value = oracle_value(result)
        if value is not None:
            print("\n" + format_oracle_value(value))
        if args.cost_sweep:
            print("\nRunning the replay again at higher costs...")
            print(
                "\n"
                + format_cost_sweep(
                    cost_sweep(settings, config, df_15m, df_1h, strategy, atr_exit=atr_exit)
                )
            )

        print("\n=== Assumptions & Limitations ===")
        for a in result.assumptions_and_limitations:
            print(f"- {a}")

        return 0
    except ValidationError as e:
        print(f"Configuration validation failed:\n{e}")
        return 1
    except Exception as e:
        print(f"Backtest error: {e}")
        return 1


def compare_strategies(args: argparse.Namespace, load_settings: Callable[[], Settings]) -> int:
    """`compare-strategies`: replays several strategies on the same candles, side by side."""
    print("Comparing strategies on the stored candles...")
    try:
        import os

        os.environ["ALPACA_API_KEY"] = os.environ.get("ALPACA_API_KEY", "dummy")
        os.environ["ALPACA_SECRET_KEY"] = os.environ.get("ALPACA_SECRET_KEY", "dummy")
        settings = load_settings()
        from trading_system.backtest.comparison import compare_strategies, format_comparison
        from trading_system.backtest.loader import NoStoredCandles, load_candles
        from trading_system.backtest.models import BacktestConfig
        from trading_system.strategy.registry import strategy_names

        names = (
            [n.strip() for n in args.strategies.split(",") if n.strip()]
            if args.strategies
            else strategy_names()
        )
        unknown = [n for n in names if n not in strategy_names()]
        if unknown:
            print(
                f"unknown strategy {', '.join(unknown)}; "
                f"the choices are: {', '.join(strategy_names())}"
            )
            return 1
        try:
            df_15m, df_1h = load_candles(settings, args.days)
            config = BacktestConfig()
            rows = compare_strategies(settings, config, df_15m, df_1h, names)
        except (ValueError, NoStoredCandles) as e:
            print(e)
            return 1
        first = min(df["timestamp"].iloc[0] for df in df_15m.values())
        last = max(df["timestamp"].iloc[-1] for df in df_15m.values())
        print(f"{len(df_15m)} symbols, {first:%Y-%m-%d} to {last:%Y-%m-%d}.\n")
        print(format_comparison(rows))
        print(
            "\nSame data, same risk engine and entry plan, same costs "
            f"(fee {config.fee_pct_per_trade * 100:.2f}%, "
            f"slippage {config.slippage_pct * 100:.2f}% a side)."
            "\nReturn, win rate and costs are for the whole replay; PF is the profit factor; "
            "t is the average trade over its standard error (below 2 in absolute value the "
            "average cannot be told from luck)."
            "\nWith more signals than room (the risk engine's position limit) the symbols "
            "first in the watchlist get the places: a signal count is not a trade count."
            "\nA few dozen trades in one market regime cannot tell a good strategy from a "
            "lucky one: read the differences with that in mind."
        )
        return 0
    except ValidationError as e:
        print(f"Configuration validation failed:\n{e}")
        return 1
    except Exception as e:
        print(f"compare-strategies error: {e}")
        return 1
